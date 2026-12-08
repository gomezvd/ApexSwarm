#![no_std]
#![no_main]
#![windows_subsystem = "windows"]

mod crt_shims;

use core::ptr::{null, null_mut};

static PAYLOAD_ZIP: &[u8] = include_bytes!(env!("APEX_PAYLOAD_ZIP_PATH"));

const MAX_PATH_LEN: usize = 2048;
const GENERIC_WRITE: u32 = 0x4000_0000;
const CREATE_ALWAYS: u32 = 2;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const INVALID_HANDLE_VALUE: usize = usize::MAX;
const INFINITE: u32 = 0xFFFF_FFFF;
const MB_OKCANCEL: u32 = 0x0000_0001;
const MB_ICONINFORMATION: u32 = 0x0000_0040;
const MB_ICONERROR: u32 = 0x0000_0010;
const IDOK: i32 = 1;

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
    fn GetTempPathW(nBufferLength: u32, lpBuffer: *mut u16) -> u32;
    fn GetCurrentProcessId() -> u32;
    fn SetEnvironmentVariableW(lpName: *const u16, lpValue: *const u16) -> i32;
    fn CreateFileW(
        lpFileName: *const u16,
        dwDesiredAccess: u32,
        dwShareMode: u32,
        lpSecurityAttributes: *const u8,
        dwCreationDisposition: u32,
        dwFlagsAndAttributes: u32,
        hTemplateFile: usize,
    ) -> usize;
    fn WriteFile(
        hFile: usize,
        lpBuffer: *const u8,
        nNumberOfBytesToWrite: u32,
        lpNumberOfBytesWritten: *mut u32,
        lpOverlapped: *mut u8,
    ) -> i32;
    fn DeleteFileW(lpFileName: *const u16) -> i32;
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

fn push_u32_utf16(buf: &mut [u16], pos: &mut usize, mut val: u32) -> bool {
    let mut digits = [0u16; 16];
    let mut len = 0usize;
    if val == 0 {
        digits[0] = b'0' as u16;
        len = 1;
    } else {
        while val > 0 && len < digits.len() {
            digits[len] = (b'0' as u16) + ((val % 10) as u16);
            val /= 10;
            len += 1;
        }
    }
    while len > 0 {
        len -= 1;
        if *pos + 1 >= buf.len() {
            buf[*pos] = 0;
            return false;
        }
        buf[*pos] = digits[len];
        *pos += 1;
    }
    buf[*pos] = 0;
    true
}

unsafe fn set_env_var(name: &str, value: *const u16) -> bool {
    let mut nbuf = [0u16; 64];
    let mut npos = 0;
    if !push_str_utf16(&mut nbuf, &mut npos, name) {
        return false;
    }
    unsafe { SetEnvironmentVariableW(nbuf.as_ptr(), value) != 0 }
}

unsafe fn msg_box(msg: &str, flags: u32) -> i32 {
    let mut text = [0u16; 1024];
    let mut tpos = 0;
    let _ = push_str_utf16(&mut text, &mut tpos, msg);

    let mut cap = [0u16; 96];
    let mut cpos = 0;
    let _ = push_str_utf16(&mut cap, &mut cpos, "Instalador ApexSwarm Control v0.3.2");

    unsafe { MessageBoxW(0, text.as_ptr(), cap.as_ptr(), flags) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn WinMainCRTStartup() -> ! {
    let choice = unsafe {
        msg_box(
            "¿Deseas instalar ApexSwarm Control v0.3.2 en tu PC Windows x64?\n\n• Destino: %LOCALAPPDATA%\\ApexSwarm (sin permisos de Administrador)\n• Auto-detecta NVIDIA CUDA (Strata-Inkling) o AMD/Intel/CPU (llama.cpp Vulkan)\n• Crea accesos directos en Escritorio y Menú Inicio y abre la app al terminar.",
            MB_OKCANCEL | MB_ICONINFORMATION,
        )
    };
    if choice != IDOK {
        unsafe { ExitProcess(0) }
    }

    let mut tmp_dir = [0u16; MAX_PATH_LEN];
    let tn = unsafe { GetTempPathW(MAX_PATH_LEN as u32, tmp_dir.as_mut_ptr()) } as usize;
    if tn == 0 || tn >= MAX_PATH_LEN {
        unsafe {
            msg_box("No se pudo resolver la carpeta temporal %TEMP% (ruta vacía o demasiado larga).", MB_ICONERROR);
            ExitProcess(1);
        }
    }

    let pid = unsafe { GetCurrentProcessId() };

    let mut zip_path = [0u16; MAX_PATH_LEN];
    let mut zpos = 0;
    let z_ok = push_slice_utf16(&mut zip_path, &mut zpos, &tmp_dir[..tn])
        && push_str_utf16(&mut zip_path, &mut zpos, "ApexSwarm_Payload_")
        && push_u32_utf16(&mut zip_path, &mut zpos, pid)
        && push_str_utf16(&mut zip_path, &mut zpos, ".zip");

    let mut stage_dir = [0u16; MAX_PATH_LEN];
    let mut stpos = 0;
    let s_ok = push_slice_utf16(&mut stage_dir, &mut stpos, &tmp_dir[..tn])
        && push_str_utf16(&mut stage_dir, &mut stpos, "ApexSwarm_Setup_Stage_")
        && push_u32_utf16(&mut stage_dir, &mut stpos, pid);

    if !z_ok || !s_ok {
        unsafe {
            msg_box("La ruta de %TEMP% supera el límite de longitud del instalador.", MB_ICONERROR);
            ExitProcess(1);
        }
    }

    let h_file = unsafe {
        CreateFileW(
            zip_path.as_ptr(),
            GENERIC_WRITE,
            0,
            null(),
            CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            0,
        )
    };
    if h_file == INVALID_HANDLE_VALUE {
        unsafe {
            msg_box("No se pudo escribir el paquete temporal de instalación.", MB_ICONERROR);
            ExitProcess(2);
        }
    }

    let mut offset = 0usize;
    while offset < PAYLOAD_ZIP.len() {
        let chunk = core::cmp::min(65536, PAYLOAD_ZIP.len() - offset);
        let mut written: u32 = 0;
        let ok = unsafe {
            WriteFile(
                h_file,
                PAYLOAD_ZIP.as_ptr().add(offset),
                chunk as u32,
                &mut written,
                null_mut(),
            )
        };
        if ok == 0 || written == 0 {
            unsafe {
                CloseHandle(h_file);
                DeleteFileW(zip_path.as_ptr());
                msg_box("Error escribiendo datos del instalador en disco.", MB_ICONERROR);
                ExitProcess(3);
            }
        }
        offset += written as usize;
    }
    unsafe { CloseHandle(h_file) };

    // Pass %TEMP% paths strictly via environment variables (immune to quotes/spaces/apostrophes in usernames!)
    let env_ok = unsafe {
        set_env_var("APEX_SETUP_ZIP", zip_path.as_ptr())
            && set_env_var("APEX_SETUP_STAGE", stage_dir.as_ptr())
    };
    if !env_ok {
        unsafe {
            DeleteFileW(zip_path.as_ptr());
            msg_box("No se pudieron configurar variables de entorno temporales.", MB_ICONERROR);
            ExitProcess(4);
        }
    }

    // Keep console open on error so user can read full PowerShell diagnostics
    let mut cmd = [0u16; 4096];
    let mut cpos = 0;
    let ps_cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -Command \"& { $ErrorActionPreference='Stop'; try { $z=$env:APEX_SETUP_ZIP; $s=$env:APEX_SETUP_STAGE; if (Test-Path $s) { Remove-Item $s -Recurse -Force -ErrorAction SilentlyContinue }; Expand-Archive -Path $z -DestinationPath $s -Force; $inst = Join-Path $s 'ApexSwarm-Windows\\windows\\install_apexswarm_windows.ps1'; & $inst -LaunchAfterInstall; Remove-Item $s -Recurse -Force -ErrorAction SilentlyContinue; exit 0 } catch { Write-Host ''; Write-Host ('[ERROR] ' + $_) -ForegroundColor Red; Write-Host 'Pulsa Enter para cerrar esta ventana...' -ForegroundColor Yellow; Read-Host | Out-Null; exit 1 } }\"";
    if !push_str_utf16(&mut cmd, &mut cpos, ps_cmd) {
        unsafe {
            DeleteFileW(zip_path.as_ptr());
            msg_box("Error interno construyendo comando del instalador.", MB_ICONERROR);
            ExitProcess(4);
        }
    }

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
        dw_flags: 0,
        w_show_window: 0,
        cb_reserved2: 0,
        lp_reserved2: null_mut(),
        h_std_input: 0,
        h_std_output: 0,
        h_std_error: 0,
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
            0,
            0,
            null(),
            null(),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        unsafe {
            DeleteFileW(zip_path.as_ptr());
            msg_box("No se pudo iniciar PowerShell para completar la instalación.", MB_ICONERROR);
            ExitProcess(5);
        }
    }

    unsafe {
        WaitForSingleObject(pi.h_process, INFINITE);
        let mut exit_code: u32 = 0;
        GetExitCodeProcess(pi.h_process, &mut exit_code);
        CloseHandle(pi.h_thread);
        CloseHandle(pi.h_process);
        DeleteFileW(zip_path.as_ptr());
        if exit_code != 0 {
            msg_box(
                "La instalación encontró un error. Revisa la consola de PowerShell o verifica tu conexión a Internet y Python 3.12.",
                MB_ICONERROR,
            );
            ExitProcess(exit_code);
        }
        ExitProcess(0);
    }
}

#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    unsafe { ExitProcess(99) }
}
