#![allow(suspicious_runtime_symbol_definitions)]

#[unsafe(no_mangle)]
pub static _fltused: i32 = 0;

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "C" {
    pub fn __chkstk();
}

#[link(name = "msvcrt", kind = "raw-dylib")]
unsafe extern "C" {
    pub fn memcpy(dest: *mut u8, src: *const u8, count: usize) -> *mut u8;
    pub fn memset(dest: *mut u8, ch: i32, count: usize) -> *mut u8;
    pub fn memcmp(lhs: *const u8, rhs: *const u8, count: usize) -> i32;
    pub fn memmove(dest: *mut u8, src: *const u8, count: usize) -> *mut u8;
    pub fn __CxxFrameHandler3();
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn _apex_keep_crt_refs(flag: i32) {
    if flag == 0x7fff_fffe {
        unsafe {
            __chkstk();
            let _ = memcpy(core::ptr::null_mut(), core::ptr::null(), 0);
            let _ = memset(core::ptr::null_mut(), 0, 0);
            let _ = memcmp(core::ptr::null(), core::ptr::null(), 0);
            let _ = memmove(core::ptr::null_mut(), core::ptr::null(), 0);
            __CxxFrameHandler3();
        }
    }
}
