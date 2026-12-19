use crate::errors::VisionResult;
use crate::volume::VolumeSample;

impl VolumeSample {
    pub fn apply_callback(
        mut self,
        config: &crate::api::CallbackConfig,
        rng: &mut rivet_core::Generator,
    ) -> VisionResult<Self> {
        self.validate()?;
        if let Some(seed) = config.sample(rng)? {
            self.volume = config.apply("volume", &self.volume, seed)?;
            if let Some(mask) = &mut self.mask {
                *mask = config.apply("mask", mask, seed)?;
            }
            if let Some(points) = &mut self.keypoints {
                *points = config.apply("keypoints", points, seed)?;
            }
            self.validate()?;
        }
        Ok(self)
    }
}
