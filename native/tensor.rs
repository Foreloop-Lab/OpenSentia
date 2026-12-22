//! A compact DLPack tensor. The consumer takes the lease by renaming the capsule.
use pyo3::{ffi, prelude::*};
use std::ffi::c_void;
use std::ptr::null_mut;

#[repr(C)]
struct Tensor {
    data: *mut c_void,
    device_type: i32,
    device_id: i32,
    ndim: i32,
    code: u8,
    bits: u8,
    lanes: u16,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

#[repr(C)]
struct Managed {
    tensor: Tensor,
    manager: *mut c_void,
    deleter: unsafe extern "C" fn(*mut Managed),
}

struct Lease {
    _allocation: Py<PyAny>,
    shape: Vec<i64>,
}

// SAFETY: the holder calls the managed tensor deleter exactly once. No Python
// API is called on a consumer thread. PyO3 defers decref until the GIL is held.
unsafe extern "C" fn release(ptr: *mut Managed) {
    let managed = Box::from_raw(ptr);
    drop(Box::from_raw(managed.manager.cast::<Lease>()));
}

unsafe extern "C" fn discard(obj: *mut ffi::PyObject) {
    if ffi::PyCapsule_IsValid(obj, c"dltensor".as_ptr()) != 0 {
        release(ffi::PyCapsule_GetPointer(obj, c"dltensor".as_ptr()).cast());
    }
}

#[pyfunction]
pub fn capsule(
    py: Python<'_>,
    allocation: Py<PyAny>,
    pointer: usize,
    shape: Vec<i64>,
    device: i32,
    float: bool,
) -> PyResult<Py<PyAny>> {
    let mut lease = Box::new(Lease {
        _allocation: allocation,
        shape,
    });
    let tensor = Tensor {
        data: pointer as *mut _,
        device_type: 2,
        device_id: device,
        ndim: lease.shape.len() as i32,
        code: if float { 2 } else { 1 },
        bits: if float { 32 } else { 8 },
        lanes: 1,
        shape: lease.shape.as_mut_ptr(),
        strides: null_mut(),
        byte_offset: 0,
    };
    let ptr = Box::into_raw(Box::new(Managed {
        tensor,
        manager: Box::into_raw(lease).cast(),
        deleter: release,
    }));
    // SAFETY: ptr and the shape are owned by the capsule or by the consumer.
    unsafe {
        let result = ffi::PyCapsule_New(ptr.cast(), c"dltensor".as_ptr(), Some(discard));
        if result.is_null() {
            release(ptr);
            return Err(PyErr::fetch(py));
        }
        Ok(Bound::from_owned_ptr(py, result).unbind())
    }
}
