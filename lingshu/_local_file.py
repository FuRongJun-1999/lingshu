"""Open local regular files without following a link in any path component."""

import ctypes
import ntpath
import os
import stat
from contextlib import ExitStack


class LocalFileError(ValueError):
    """The path is outside the supported local regular-file boundary."""


def _is_windows() -> bool:
    return os.name == "nt"


def _windows_drive_type(drive: str) -> int:
    return int(ctypes.windll.kernel32.GetDriveTypeW(drive + "\\"))


def _is_network_path(path: str) -> bool:
    normalized = path.replace("/", "\\")
    if normalized.startswith("\\\\"):
        return True
    if _is_windows():
        drive, _ = ntpath.splitdrive(normalized)
        if drive:
            try:
                # Only local fixed/removable drives are allowed. DRIVE_REMOTE, unknown,
                # and unrecognized types fail closed before any file stat/open call.
                return _windows_drive_type(drive) not in (2, 3)
            except (OSError, AttributeError, TypeError, ValueError, ctypes.ArgumentError):
                # An unavailable Win32 query cannot establish that the drive is local.
                return True
    return False


def _open_posix_file(path: str) -> int:
    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise LocalFileError("本平台无法安全打开本地文件路径")
    components = path.lstrip("/").split("/")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as directories:
        root = os.open("/", flags | os.O_DIRECTORY)
        directories.callback(os.close, root)
        for component in components[:-1]:
            root = os.open(component, flags | os.O_DIRECTORY, dir_fd=root)
            directories.callback(os.close, root)
        return os.open(components[-1], flags | os.O_NONBLOCK, dir_fd=root)


def _open_windows_file(path: str) -> int:
    """Open a file relative to a local volume handle with reparse processing disabled."""
    import msvcrt
    from ctypes import wintypes

    class UnicodeString(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.USHORT), ("max_length", wintypes.USHORT),
            ("buffer", wintypes.LPWSTR),
        ]

    class ObjectAttributes(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.ULONG), ("root", wintypes.HANDLE),
            ("name", ctypes.POINTER(UnicodeString)), ("flags", wintypes.ULONG),
            ("security", wintypes.LPVOID), ("quality", wintypes.LPVOID),
        ]

    class IoStatusBlock(ctypes.Structure):
        _fields_ = [("status_or_pointer", wintypes.LPVOID), ("information", ctypes.c_size_t)]

    drive, tail = ntpath.splitdrive(path)
    relative = tail.removeprefix("\\")
    if (len(drive) != 2 or drive[1] != ":" or not tail.startswith("\\")
            or ":" in relative or "\x00" in relative):
        raise LocalFileError("必须使用本地文件路径")
    encoded = relative.encode("utf-16-le", errors="surrogatepass")
    if len(encoded) > 65532:
        raise LocalFileError("文件路径过长")

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    volume_name = kernel.GetVolumeNameForVolumeMountPointW
    volume_name.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    volume_name.restype = wintypes.BOOL
    volume = ctypes.create_unicode_buffer(50)
    if not volume_name(drive + "\\", volume, len(volume)):
        raise ctypes.WinError(ctypes.get_last_error())

    create_file = kernel.CreateFileW
    create_file.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create_file.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL
    share_all = 0x7  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    root = create_file(volume.value, 0x80, share_all, None, 3, 0x02000000, None)
    if root == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    try:
        native = ctypes.WinDLL("ntdll")
        open_file = native.NtCreateFile
        open_file.argtypes = [
            ctypes.POINTER(wintypes.HANDLE), wintypes.ULONG,
            ctypes.POINTER(ObjectAttributes), ctypes.POINTER(IoStatusBlock), wintypes.LPVOID,
            wintypes.ULONG, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG,
            wintypes.LPVOID, wintypes.ULONG,
        ]
        open_file.restype = wintypes.LONG
        # Pass a counted UTF-16 buffer so astral characters use their full byte length.
        name_buffer = ctypes.create_string_buffer(encoded + b"\x00\x00")
        name = UnicodeString(len(encoded), len(encoded) + 2,
                             ctypes.cast(name_buffer, wintypes.LPWSTR))
        no_reparse_case_insensitive = 0x1040  # OBJ_DONT_REPARSE | OBJ_CASE_INSENSITIVE
        attributes = ObjectAttributes(ctypes.sizeof(ObjectAttributes), root,
                                      ctypes.pointer(name), no_reparse_case_insensitive,
                                      None, None)
        handle = wintypes.HANDLE()
        # FILE_GENERIC_READ, FILE_OPEN, FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE.
        status = open_file(ctypes.byref(handle), 0x00120089, ctypes.byref(attributes),
                           ctypes.byref(IoStatusBlock()), None, 0, share_all, 1, 0x60, None, 0)
        if status < 0:
            if status & 0xFFFFFFFF == 0xC000050B:  # STATUS_REPARSE_POINT_ENCOUNTERED
                raise LocalFileError("不允许通过符号链接或重解析点读取文件")
            raise OSError(f"无法打开本地卷上的文件 (NTSTATUS 0x{status & 0xFFFFFFFF:08X})")
        try:
            return msvcrt.open_osfhandle(handle.value, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
        except OSError:
            close_handle(handle)
            raise
    finally:
        close_handle(root)


def open_regular_file(path: str):
    """Return a binary reader for a verified regular file."""
    if not path.strip() or "\x00" in path or "://" in path:
        raise LocalFileError("必须使用有效的本地文件路径")
    if path.replace("/", "\\").startswith("\\\\"):
        raise LocalFileError("不允许访问 UNC 或映射网络路径")
    path = os.path.abspath(path)
    if _is_network_path(path):
        raise LocalFileError("不允许访问 UNC 或映射网络路径")

    descriptor = _open_windows_file(path) if _is_windows() else _open_posix_file(path)
    with ExitStack() as cleanup:
        cleanup.callback(os.close, descriptor)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise LocalFileError("必须使用本地普通文件")
        stream = os.fdopen(descriptor, "rb")
        cleanup.pop_all()
    return stream
