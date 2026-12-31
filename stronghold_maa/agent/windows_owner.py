"""Create new Windows preference files under the account that launched the app.

On an elevated token the default owner can be Administrators. An updater's
private directory may grant access via OWNER RIGHTS, so a later non-elevated
launch then loses access on every atomic replacement. Specify only the owner
on creation. Leave inheritance to Windows and never change an existing ACL.
"""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w
from functools import lru_cache
import msvcrt
import os


class _SecurityAttributes(c.Structure):
    _fields_ = [("length", w.DWORD), ("descriptor", w.LPVOID), ("inherit", w.BOOL)]


_kernel = c.WinDLL("kernel32", use_last_error=True)
_sec = c.WinDLL("advapi32", use_last_error=True)


def _api(lib, name, result, *args):
    func = getattr(lib, name)
    func.argtypes = args
    func.restype = result
    return func


_close = _api(_kernel, "CloseHandle", w.BOOL, w.HANDLE)
_create = _api(_kernel, "CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD,
               c.POINTER(_SecurityAttributes), w.DWORD, w.DWORD, w.HANDLE)
_info = _api(_sec, "GetTokenInformation", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPDWORD)


def _check(ok):
    if not ok:
        raise c.WinError(c.get_last_error())


def _identity(token, kind):
    # TOKEN_USER and TOKEN_OWNER both start with a PSID into this buffer.
    size = w.DWORD()
    _info(token, kind, None, 0, c.byref(size))
    if not size.value:
        raise c.WinError(c.get_last_error())
    data = c.create_string_buffer(size.value)
    _check(_info(token, kind, data, len(data), c.byref(size)))
    return data


@lru_cache(maxsize=1)
def _account():
    token = w.HANDLE()
    process = _api(_kernel, "GetCurrentProcess", w.HANDLE)
    get_token = _api(_sec, "OpenProcessToken", w.BOOL, w.HANDLE, w.DWORD, w.PHANDLE)
    _check(get_token(process(), 8, c.byref(token)))  # TOKEN_QUERY
    try:
        user = _identity(token, 1)  # TokenUser
        owner = _identity(token, 4)  # TokenOwner
        same = _api(_sec, "EqualSid", w.BOOL, w.LPVOID, w.LPVOID)
        return user, bool(same(c.c_void_p.from_buffer(user), c.c_void_p.from_buffer(owner)))
    finally:
        _close(token)


def _create_owned(path, user):
    # Absolute SECURITY_DESCRIPTOR (revision 1). No DACL or SACL override.
    sd = c.create_string_buffer(64)
    initialize = _api(_sec, "InitializeSecurityDescriptor", w.BOOL, w.LPVOID, w.DWORD)
    set_owner = _api(_sec, "SetSecurityDescriptorOwner", w.BOOL, w.LPVOID, w.LPVOID, w.BOOL)
    _check(initialize(sd, 1))
    _check(set_owner(sd, c.c_void_p.from_buffer(user), False))
    sa = _SecurityAttributes(c.sizeof(_SecurityAttributes), c.addressof(sd), False)
    # GENERIC_READ | GENERIC_WRITE, share read/write, CREATE_NEW, normal file.
    handle = _create(path, 0xC0000000, 3, c.byref(sa), 1, 0x80, None)
    _check(handle != c.c_void_p(-1).value)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDWR | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _close(handle)
        raise


def open_exclusive(path, flags):
    if not flags & os.O_EXCL or not flags & os.O_CREAT:
        raise ValueError("Only new files can be created with a specified owner")
    user, is_owner = _account()
    if is_owner:
        return os.open(path, flags, 0o600)
    return _create_owned(path, user)
