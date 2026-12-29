from __future__ import annotations

import tempfile
from pathlib import Path

from app.autopilot import _detect_cross_file_mismatch, _verify_cargo_toml_file
from app.git_verifier import _compact_cargo_errors
from app.models import Project
from app.workspace import build_workspace_symbol_map, get_language_strict_rules


def test_project_graphical_mode_default_and_serialization():
    p = Project(name="Demo", workspace_path="/tmp/demo")
    assert p.graphical_mode is False
    p2 = Project(name="Game", workspace_path="/tmp/game", graphical_mode=True)
    assert p2.model_dump()["graphical_mode"] is True


def test_compact_cargo_errors_strips_warnings_and_linker_flags():
    raw = """warning: unused field `edition` in `workspace.package`
 --> Cargo.toml:15:1
  |
15 | edition = "2021"
  | ^^^^^^^
warning: unused imports: `PickupKind`
 --> crates/combat/src/lib.rs:2:10
  |
2 | use core::PickupKind;
  |           ^^^^^^^^^^
   Compiling hud v0.1.0 (/tmp/demo/crates/hud)
error[E0425]: cannot find value `foo` in this scope
  --> crates/hud/src/lib.rs:42:5
   |
42 |     foo();
   |     ^^^ not found in this scope
Caused by: rustc --crate-name hud -L dependency=/a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t/u/v/w/x/y/z """ + ("-L dependency=/very/long/path " * 15)

    compacted = _compact_cargo_errors(raw)
    assert "unused field" not in compacted
    assert "unused imports" not in compacted
    assert "-L dependency=/very/long/path" not in compacted
    assert "error[E0425]: cannot find value `foo`" in compacted
    assert "crates/hud/src/lib.rs:42:5" in compacted


def test_workspace_symbol_map_extracts_rust_and_go_contracts():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["crates/core"]\n[workspace.dependencies]\nbevy = "0.15"\n', encoding="utf-8")
        core_src = ws / "crates" / "core" / "src"
        core_src.mkdir(parents=True)
        (core_src / "lib.rs").write_text(
            "pub enum AppState {\n    Menu,\n    Playing,\n    Paused,\n}\n"
            "pub struct KeyBindings {\n    pub accelerate: u32,\n    pub brake: u32,\n}\n"
            "pub fn init_core(x: f32) {}\n",
            encoding="utf-8",
        )
        (ws / "main.go").write_text(
            "package main\ntype Engine struct { Speed float64 }\nfunc StartServer(port int) error { return nil }\n",
            encoding="utf-8",
        )

        sym_map = build_workspace_symbol_map(str(ws))
        assert "enum AppState (Menu|Playing|Paused)" in sym_map
        assert "struct KeyBindings (accelerate:u32, brake:u32)" in sym_map
        assert "fn init_core(x: f32)" in sym_map
        assert "struct Engine" in sym_map
        assert "func StartServer(port int)" in sym_map

        rules = get_language_strict_rules(str(ws), ["crates/hud/src/lib.rs"])
        assert "CHEATSHEET BEVY 0.15" in rules
        assert "ButtonBundle" in rules
        assert "fetch_next()" in rules


def test_rust_case22_catches_sibling_error_and_ignores_unrelated_warning():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "crates" / "combat" / "src").mkdir(parents=True)
        (ws / "crates" / "hud" / "src").mkdir(parents=True)
        (ws / "crates" / "game" / "src").mkdir(parents=True)
        (ws / "crates" / "combat" / "src" / "lib.rs").write_text("pub fn a() {}\n", encoding="utf-8")
        (ws / "crates" / "hud" / "src" / "lib.rs").write_text("pub fn b() {}\n", encoding="utf-8")
        (ws / "crates" / "game" / "src" / "visuals.rs").write_text("pub fn c() {}\n", encoding="utf-8")

        # 1) Warning en combat + error en target (hud) -> NO debe disparar reparación cruzada en combat
        err_in_target = (
            "warning: unused variable `dt`\n"
            " --> crates/combat/src/lib.rs:42:9\n"
            "error[E0425]: cannot find value `x`\n"
            " --> crates/hud/src/lib.rs:10:5\n"
            "error: could not compile `hud`\n"
        )
        m1 = _detect_cross_file_mismatch(err_in_target, str(ws), ["crates/hud/src/lib.rs"])
        assert m1 is None, f"Falso positivo detectado: {m1}"

        # 2) Error truncado en módulo hermano (visuals.rs) cuando target es main.rs -> SÍ debe disparar Case #22
        err_in_sibling = (
            "no field `height` on type `TextureDescriptor`\n"
            " --> crates/game/src/visuals.rs:216:43\n"
            "error: could not compile `game`\n"
        )
        m2 = _detect_cross_file_mismatch(err_in_sibling, str(ws), ["crates/game/src/main.rs"])
        assert m2 is not None and m2["source_file"] == "crates/game/src/visuals.rs", m2


def test_verify_cargo_toml_rejects_package_in_virtual_root():
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "crates" / "core").mkdir(parents=True)
        (ws / "crates" / "core" / "Cargo.toml").write_text('[package]\nname="core"\nversion="0.1.0"\nedition="2021"\n', encoding="utf-8")
        (ws / "Cargo.toml").write_text('[workspace]\nmembers=["crates/core"]\n[[bin]]\nname="x"\n', encoding="utf-8")
        res = _verify_cargo_toml_file(str(ws), "Cargo.toml")
        assert res["ok"] is False
        assert "bin" in res["output"]


if __name__ == "__main__":
    test_project_graphical_mode_default_and_serialization()
    test_compact_cargo_errors_strips_warnings_and_linker_flags()
    test_workspace_symbol_map_extracts_rust_and_go_contracts()
    test_rust_case22_catches_sibling_error_and_ignores_unrelated_warning()
    test_verify_cargo_toml_rejects_package_in_virtual_root()
    print("ALL 5 AUTONOMY UPGRADE TESTS PASSED!")
