#![no_std]
#![no_main]
#![windows_subsystem = "windows"]

mod crt_shims;

use core::ptr::{null, null_mut};

const MAX_PATH_LEN: usize = 2048;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const STARTF_USESTDHANDLES: u32 = 0x0000_0100;
const GENERIC_WRITE: u32 = 0x4000_0000;
const FILE_SHARE_READ: u32 = 0x0000_0001;
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
const CREATE_ALWAYS: u32 = 2;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const INVALID_HANDLE_VALUE: usize = usize::MAX;
const INFINITE: u32 = 0xFFFF_FFFF;
const MB_ICONERROR: u32 = 0x0000_0010;
const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;

#[repr(C)]
struct SecurityAttributes {
    n_length: u32,
    lp_security_descriptor: *mut u8,
    b_inherit_handle: i32,
}

#[repr(C)]
struct StartupInfoW {
    cb: u32,
    lp_reserved: *mut u16,
    lp_desktop: *mut u16,
    lp_title: *mut u16,
    dw_x: u32,
    dw_y: u32,
    dw_x_size: u32,
    dw_y_size: u32,
    dw_x_count_chars: u32,
    dw_y_count_chars: u32,
    dw_fill_attribute: u32,
    dw_flags: u32,
    w_show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    h_std_input: usize,
    h_std_output: usize,
    h_std_error: usize,
}

#[repr(C)]
struct ProcessInformation {
    h_process: usize,
    h_thread: usize,
    dw_process_id: u32,
    dw_thread_id: u32,
}

#[link(name = "kernel32", kind = "raw-dylib")]
unsafe extern "system" {
    fn GetModuleFileNameW(hModule: usize, lpFilename: *mut u16, nSize: u32) -> u32;
    fn GetFileAttributesW(lpFileName: *const u16) -> u32;
    fn GetEnvironmentVariableW(lpName: *const u16, lpBuffer: *mut u16, nSize: u32) -> u32;
    fn CreateDirectoryW(lpPathName: *const u16, lpSecurityAttributes: *const u8) -> i32;
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: *const SecurityAttributes,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: usize,
    ) -> usize;
    fn CreateProcessW(
        lpApplicationName: *const u16,
        lpCommandLine: *mut u16,
        lpProcessAttributes: *const u8,
        lpThreadAttributes: *const u8,
        bInheritHandles: i32,
        dwCreationFlags: u32,
        lpEnvironment: *const u8,
        lpCurrentDirectory: *const u16,
        lpStartupInfo: *const StartupInfoW,
        lpProcessInformation: *mut ProcessInformation,
    ) -> i32;
    fn WaitForSingleObject(hHandle: usize, dwMilliseconds: u32) -> u32;
    fn GetExitCodeProcess(hProcess: usize, lpExitCode: *mut u32) -> i32;
    fn CloseHandle(hObject: usize) -> i32;
    fn ExitProcess(uExitCode: u32) -> !;
}

#[link(name = "user32", kind = "raw-dylib")]
unsafe extern "system" {
    fn MessageBoxW(hWnd: usize, lpText: *const u16, lpCaption: *const u16, uType: u32) -> i32;
}

fn push_str_utf16(buf: &mut [u16], pos: &mut usize, s: &str) -> bool {
    for u in s.encode_utf16() {
        if *pos + 1 >= buf.len() {
            buf[*pos] = 0;
            return false;
        }
        buf[*pos] = u;
        *pos += 1;
    }
    buf[*pos] = 0;
    true
}

fn push_slice_utf16(buf: &mut [u16], pos: &mut usize, slice: &[u16]) -> bool {
    for &u in slice {
        if u == 0 {
            break;
        }
        if *pos + 1 >= buf.len() {
            buf[*pos] = 0;
            return false;
        }
        buf[*pos] = u;
        *pos += 1;
    }
    buf[*pos] = 0;
    true
}

unsafe fn file_exists(path: *const u16) -> bool {
    let attr = unsafe { GetFileAttributesW(path) };
    attr != INVALID_FILE_ATTRIBUTES
}

unsafe fn show_error(msg: &str) {
    let mut text = [0u16; 512];
    let mut tpos = 0;
    let _ = push_str_utf16(&mut text, &mut tpos, msg);

    let mut cap = [0u16; 64];
    let mut cpos = 0;
    let _ = push_str_utf16(&mut cap, &mut cpos, "ApexSwarm Control v0.3.2");

    unsafe {
        MessageBoxW(0, text.as_ptr(), cap.as_ptr(), MB_ICONERROR);
    }
}

unsafe fn open_launcher_log() -> usize {
    let mut env_name = [0u16; 32];
    let mut npos = 0;
    let _ = push_str_utf16(&mut env_name, &mut npos, "LOCALAPPDATA");

    let mut base = [0u16; MAX_PATH_LEN];
    let bn = unsafe { GetEnvironmentVariableW(env_name.as_ptr(), base.as_mut_ptr(), MAX_PATH_LEN as u32) } as usize;
    if bn == 0 || bn >= MAX_PATH_LEN {
        return INVALID_HANDLE_VALUE;
    }

    let mut dir = [0u16; MAX_PATH_LEN];
    let mut dpos = 0;
    if !push_slice_utf16(&mut dir, &mut dpos, &base[..bn]) || !push_str_utf16(&mut dir, &mut dpos, "\\ApexSwarm") {
        return INVALID_HANDLE_VALUE;
    }
    unsafe { CreateDirectoryW(dir.as_ptr(), null()) };

    if !push_str_utf16(&mut dir, &mut dpos, "\\logs") {
        return INVALID_HANDLE_VALUE;
    }
    unsafe { CreateDirectoryW(dir.as_ptr(), null()) };

    if !push_str_utf16(&mut dir, &mut dpos, "\\launcher.log") {
        return INVALID_HANDLE_VALUE;
    }

    let sa = SecurityAttributes {
        n_length: core::mem::size_of::<SecurityAttributes>() as u32,
        lp_security_descriptor: null_mut(),
        b_inherit_handle: 1,
    };
    unsafe {
        CreateFileW(
            dir.as_ptr(),
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa,
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            0,
        )
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn WinMainCRTStartup() -> ! {
    let mut exe_buf = [0u16; MAX_PATH_LEN];
    let n = unsafe { GetModuleFileNameW(0, exe_buf.as_mut_ptr(), MAX_PATH_LEN as u32) } as usize;
    if n == 0 || n >= MAX_PATH_LEN {
        unsafe {
            show_error("No se pudo resolver la ruta de ApexSwarm Control.exe (ruta vacía o demasiado larga).");
            ExitProcess(1);
        }
    }

    let mut last_sep = 0usize;
    let mut found_sep = false;
    for i in 0..n {
        if exe_buf[i] == b'\\' as u16 || exe_buf[i] == b'/' as u16 {
            last_sep = i;
            found_sep = true;
        }
    }
    if !found_sep || last_sep == 0 {
        unsafe {
            show_error("Directorio de instalación de ApexSwarm inválido.");
            ExitProcess(1);
        }
    }
    let dir_slice = &exe_buf[..last_sep];

    // Candidate 1: <exe_dir>\app\windows\start_apexswarm_windows.ps1 (installed layout)
    let mut script_path = [0u16; MAX_PATH_LEN];
    let mut spos = 0;
    let ok1 = push_slice_utf16(&mut script_path, &mut spos, dir_slice)
        && push_str_utf16(&mut script_path, &mut spos, "\\app\\windows\\start_apexswarm_windows.ps1");

    if !ok1 || !unsafe { file_exists(script_path.as_ptr()) } {
        // Candidate 2: <exe_dir>\start_apexswarm_windows.ps1 (portable windows\ folder)
        spos = 0;
        let ok2 = push_slice_utf16(&mut script_path, &mut spos, dir_slice)
            && push_str_utf16(&mut script_path, &mut spos, "\\start_apexswarm_windows.ps1");
        if !ok2 || !unsafe { file_exists(script_path.as_ptr()) } {
            unsafe {
                show_error("No se encontró start_apexswarm_windows.ps1. Ejecuta primero ApexSwarm-Windows-Setup-0.3.2.exe.");
                ExitProcess(1);
            }
        }
    }

    // Pass -OpenUI -WaitForUI so closing the app window cleanly shuts down the stack just like macOS!
    let mut cmd = [0u16; 4096];
    let mut cpos = 0;
    let cmd_ok = push_str_utf16(
        &mut cmd,
        &mut cpos,
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"",
    ) && push_slice_utf16(&mut cmd, &mut cpos, &script_path[..spos])
        && push_str_utf16(&mut cmd, &mut cpos, "\" -OpenUI -WaitForUI");
    if !cmd_ok {
        unsafe {
            show_error("La ruta de instalación supera la longitud máxima de línea de comandos.");
            ExitProcess(2);
        }
    }

    let mut work_dir = [0u16; MAX_PATH_LEN];
    let mut wpos = 0;
    if !push_slice_utf16(&mut work_dir, &mut wpos, dir_slice) {
        unsafe {
            show_error("Ruta de directorio de trabajo demasiado larga.");
            ExitProcess(2);
        }
    }

    let h_log = unsafe { open_launcher_log() };
    let use_log = h_log != INVALID_HANDLE_VALUE;

    let si = StartupInfoW {
        cb: core::mem::size_of::<StartupInfoW>() as u32,
        lp_reserved: null_mut(),
        lp_desktop: null_mut(),
        lp_title: null_mut(),
        dw_x: 0,
        dw_y: 0,
        dw_x_size: 0,
        dw_y_size: 0,
        dw_x_count_chars: 0,
        dw_y_count_chars: 0,
        dw_fill_attribute: 0,
        dw_flags: if use_log { STARTF_USESTDHANDLES } else { 0 },
        w_show_window: 0,
        cb_reserved2: 0,
        lp_reserved2: null_mut(),
        h_std_input: 0,
        h_std_output: if use_log { h_log } else { 0 },
        h_std_error: if use_log { h_log } else { 0 },
    };
    let mut pi = ProcessInformation {
        h_process: 0,
        h_thread: 0,
        dw_process_id: 0,
        dw_thread_id: 0,
    };

    let ok = unsafe {
        CreateProcessW(
            null(),
            cmd.as_mut_ptr(),
            null(),
            null(),
            if use_log { 1 } else { 0 },
            CREATE_NO_WINDOW,
            null(),
            work_dir.as_ptr(),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        unsafe {
            if use_log {
                CloseHandle(h_log);
            }
            show_error("No se pudo ejecutar PowerShell para iniciar ApexSwarm Control.");
            ExitProcess(3);
        }
    }

    unsafe {
        WaitForSingleObject(pi.h_process, INFINITE);
        let mut exit_code: u32 = 0;
        GetExitCodeProcess(pi.h_process, &mut exit_code);
        CloseHandle(pi.h_thread);
        CloseHandle(pi.h_process);
        if use_log {
            CloseHandle(h_log);
        }
        if exit_code != 0 {
            show_error("ApexSwarm Control encontró un error al arrancar. Revisa %LOCALAPPDATA%\\ApexSwarm\\logs\\launcher.log.");
            ExitProcess(exit_code);
        }
        ExitProcess(0);
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    unsafe { ExitProcess(99) }
}
