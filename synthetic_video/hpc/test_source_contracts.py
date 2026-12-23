"""Checks for portable source discovery and repository contribution contracts."""
import ast
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate_unity import find_editor


class SourceContractTests(unittest.TestCase):
    def test_editor_uses_explicit_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            editor = Path(temp) / "ConfiguredUnity"
            editor.touch()
            with patch("generate_unity.shutil.which", return_value=None):
                self.assertEqual(find_editor(str(editor)), editor.resolve())

    def test_editor_can_be_discovered_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            editor = Path(temp) / "Unity"
            editor.touch()
            with patch("generate_unity.shutil.which", return_value=str(editor)):
                self.assertEqual(find_editor(), editor)

    def test_missing_editor_requests_configuration(self) -> None:
        with patch("generate_unity.shutil.which", return_value=None):
            with self.assertRaisesRegex(ValueError, "UNITY_EDITOR"):
                find_editor()

    def test_python_function_signatures_have_annotations(self) -> None:
        for source in [*ROOT.glob("*.py"), *ROOT.joinpath("hpc").glob("*.py")]:
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    with self.subTest(source=source.name, function=node.name):
                        self.assertIsNotNone(node.returns)
                        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
                        arguments += [arg for arg in [node.args.vararg, node.args.kwarg] if arg]
                        for argument in arguments:
                            if argument.arg not in {"self", "cls"}:
                                self.assertIsNotNone(argument.annotation)


if __name__ == "__main__":
    unittest.main()
