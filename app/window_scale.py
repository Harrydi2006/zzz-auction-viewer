"""Windows DPI contexts are pointer-sized pseudo-handles, not 32-bit integers."""
import ctypes as c

user=c.windll.user32
set_process=user.SetProcessDpiAwarenessContext
set_process.argtypes=[c.c_void_p]
set_process.restype=c.c_int
set_thread=user.SetThreadDpiAwarenessContext
set_thread.argtypes=[c.c_void_p]
set_thread.restype=c.c_void_p
get_context=user.GetThreadDpiAwarenessContext
get_context.argtypes=[]
get_context.restype=c.c_void_p
get_level=user.GetAwarenessFromDpiAwarenessContext
get_level.argtypes=[c.c_void_p]
get_level.restype=c.c_int
PER_MONITOR_V2=c.c_void_p(-4)

def physical_coordinates():
    # Both the UI and WGC callback threads query GetClientRect/ClientToScreen.
    if get_level(get_context())!=2:
        set_thread(PER_MONITOR_V2)
    return get_level(get_context())==2

def initialize():
    # Another library may already have set a process default. Check the
    # effective thread mode even if changing the process default was refused.
    set_process(PER_MONITOR_V2)
    return physical_coordinates()

