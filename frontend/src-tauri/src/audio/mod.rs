//! Audio subsystem — re-exports submodules.
pub mod capture;
pub mod devices;
pub mod dsp;
pub mod guidance;
#[cfg(target_os = "linux")]
pub mod linux;
pub mod routing;
