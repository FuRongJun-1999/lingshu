"""Release Windows DLL registrations for every native-engine exit path."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("numpy")
from lingshu.world.reconstruct import depth


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    library = tmp_path / "adapter.dll"
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    loader = Mock()
    directories = [Mock(), Mock()]
    register = Mock(side_effect=directories)
    monkeypatch.setattr(depth, "os", SimpleNamespace(
        name="nt", add_dll_directory=register, fsencode=os.fsencode,
    ))
    monkeypatch.setattr(depth.ctypes, "CDLL", loader)
    loader.return_value.da_capi_load.return_value = 1
    return library, runtime_dir, tmp_path / "model.gguf", register, directories, loader


def test_engine_unregisters_directories_after_freeing_native_context(runtime):
    library, runtime_dir, model, register, directories, loader = runtime
    free = loader.return_value.da_capi_free

    with depth.DepthEngine(library, model, runtime_dir) as engine:
        assert [call.args[0] for call in register.call_args_list] == [
            str(library.parent), str(runtime_dir),
        ]
        free.assert_not_called()
        for directory in directories:
            directory.close.assert_not_called()
            directory.close.side_effect = lambda: free.assert_called_once_with(1)

    engine.close()
    free.assert_called_once_with(1)
    for directory in directories:
        directory.close.assert_called_once_with()


@pytest.mark.parametrize("stage", ["registration", "library", "symbols", "model"])
def test_engine_unregisters_directories_after_initialization_failure(runtime, stage):
    library, runtime_dir, model, register, directories, loader = runtime
    if stage == "registration":
        register.side_effect = [directories[0], OSError("directory unavailable")]
        error, message, opened = OSError, "directory unavailable", 1
    elif stage == "library":
        loader.side_effect = OSError("library unavailable")
        error, message, opened = OSError, "library unavailable", 2
    elif stage == "symbols":
        loader.return_value = object()
        error, message, opened = RuntimeError, "missing the reconstruction C API", 2
    else:
        loader.return_value.da_capi_load.return_value = None
        error, message, opened = RuntimeError, "DA3 could not load model", 2

    with pytest.raises(error, match=message):
        depth.DepthEngine(library, model, runtime_dir)

    for directory in directories[:opened]:
        directory.close.assert_called_once_with()
    for directory in directories[opened:]:
        directory.close.assert_not_called()
