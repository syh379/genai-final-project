import json
import math
import typing

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DModel
from diffusers.schedulers.scheduling_ddpm import DDPMSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

NUM_CLASSES = 7
SCHEDULES = {"linear": "linear", "cosine": "squaredcos_cap_v2", "sigmoid": "sigmoid", "compress0.5": ((0.34, 1.595, "sharp", 0.5)),
             "compress0.25": (0.34, 1.595, "sharp", 0.25), "compress0.5_dz": (0.59, 1.90, "sharp", 0.5), "compress0.25_dz": (0.59, 1.90, "sharp", 0.25),
             "compress0.1": (0.34, 1.595, "sharp", 0.1), "compress0.1_dz": (0.59, 1.90, "sharp", 0.1)}


def custom_beta(noise_start, noise_end, spike_type, scale):
    # band is just the noise band we want the spike to cover, for default we can just use Dodson's noise band? the noise band they identified is [0.55, 1.3], and converted to timestep this is [125, 325], and they said the boundaries are fuzzy and need further work, the experiment they ran that had the lowest memorization used [100, 350], since they also used 1000 timesteps with a linear scheduler, we directly used [100, 350] but ig more strictly we should use the [0.55, 1.3] noise band
    # type can be "sharp" or "smooth"
    # scale is how much we want to compress it during the danger zone, say if we originally spend 250 timesteps in this danger zone, we now want to spend half of the amount of time, then the factor is 0.5, originally I thought we can use the peak height but actually the peak height is derived by the bump type and the scale

    # convert noise band to timestep band
    # get the baseline linear scheduler
    linear = DDPMScheduler(num_train_timesteps=1000, beta_schedule="linear")
    betas = linear.betas
    cumulative_alphas = linear.alphas_cumprod
    # calculate the noise/sigmas so we can find which sigmas are within the noise band
    sigmas_ho = torch.sqrt(1 - cumulative_alphas).tolist()  # this is the noise std defined in Ho et al's DDPM
    sigmas_dodson = torch.sqrt((1 - cumulative_alphas) / cumulative_alphas).tolist()  # dodson rewrote the expression in this way, maybe we should use the same convention as dodson?

    # original: sqrt(alpha) * x_0 + sqrt(1-alpha)*noise
    # dodson convention: x_0 + sqrt((1-alpha)/alpha) * noise

    timestep_start = 0
    timestep_end = 0
    for i, sigma in enumerate(sigmas_dodson):
        if sigma > noise_start:
            timestep_start = i  # timestep is 0 indexed [0, 999]
            break
    for i, sigma in enumerate(sigmas_dodson):
        if sigma > noise_end:
            timestep_end = i - 1
            break

    # the default is the linear scheduler so we can take that and segment it first into timestep 0 to timestep_start, timestep_start to timestep_end, and timestep_end to 999
    seg1_alphas = cumulative_alphas[0:timestep_start]
    # seg2 is inclusive of t_start and t_end
    seg2_alphas = cumulative_alphas[timestep_start:timestep_end + 1]  # for seg2, we want to add the spike
    seg3_alphas = cumulative_alphas[timestep_end + 1:1000]

    # we want to reallocate the timesteps across the 3 segments based on the scale factor so overall it's still 1000 timesteps but we spend less time in the danger zone
    len_seg2_original = timestep_end - timestep_start + 1
    len_seg2_resample = round(scale * len_seg2_original)
    timesteps_to_reallocate = len_seg2_original - len_seg2_resample

    # the reallocation strategy is a design decision we need to make, we can give timesteps_to_reallocate all to seg1 or all to seg3, or we can proportionally distribute to seg1 and seg3, so seg1 and seg3 will be stretched to accommodate for seg2 being compressed in terms of timesteps
    # proportionally
    timesteps_allocated_to_seg1 = math.floor(timesteps_to_reallocate * (len(seg1_alphas) / (len(seg1_alphas) + len(seg3_alphas))))
    timesteps_allocated_to_seg3 = timesteps_to_reallocate - timesteps_allocated_to_seg1
    len_seg1_resample = len(seg1_alphas) + timesteps_allocated_to_seg1
    len_seg3_resample = len(seg3_alphas) + timesteps_allocated_to_seg3

    assert (len_seg1_resample + len_seg2_resample + len_seg3_resample == 1000)

    # now we know the number of timesteps to each segment, we resample. We want to determine this new cumulative alpha curve (now with a sharper drop through the middle noise band) and then the beta curve can be derived from that
    seg1_resample = resample(seg1_alphas, len_seg1_resample, spike_type)
    seg2_resample = resample(seg2_alphas, len_seg2_resample, spike_type)
    seg3_resample = resample(seg3_alphas, len_seg3_resample, spike_type)

    # combine the segments together to arrive at a new custom cumulative alphas curve, then derive betas, beta_t = 1 - cum_alpha_t / cum_alpha_t-1

    custom_cumulative_alphas = torch.cat([seg1_resample, seg2_resample, seg3_resample]).tolist()
    custom_betas = torch.tensor([1 - cumulative_alpha / custom_cumulative_alphas[i - 1] for i, cumulative_alpha in enumerate(custom_cumulative_alphas[1:], start=1)])  # start from the second alpha cuz the first doesn't have a prev alpha
    custom_betas = torch.cat([torch.tensor([1 - custom_cumulative_alphas[0]]), custom_betas])  # prepend the first beta_0 = 1 - cum_alpha_1 / 1

    return custom_betas


def resample(original, num_steps, spike_type="sharp"):
    # given the original and the number of steps we want, we resample, if num_steps < original steps, then we sample less, if num_steps > original steps, we interpolate values in between original steps to fill in

    # another design decision to make: do we want to linear interpolate, or do smoother interpolation? regardless, the parts that join the segments together will be a bit abrupt, and, depending on the spike type, we might want to try to vary the resampling rate to create a smoother transition between the segments

    if spike_type == "sharp":
        # with linear interpolation
        arr = np.asarray(original)
        original_idx = np.linspace(0, 1, len(arr))
        new_idx = np.linspace(0, 1, num_steps)

        return torch.tensor(np.interp(new_idx, original_idx, arr))
    else:
        # TODO
        pass


# in diffusion/sample.py, we will add an argument to specify the gamma, but the actual part of the code that works with the variance stuff is in diffusion/common.py, and since we can't modify the imported package where they defined the _make_variance function in DDPMScheduler, we will create our own gamma-scaled DDPM scheduler class that will wrap around the original DDPMScheduler

def gamma(sigma, noise_start, noise_end, scale=1.1):
    # either 1.1 or 1.2 for the initial choice - starting with 1.1
    if sigma > noise_start and sigma <= noise_end:
        return scale 

    return 1.0 # should return a factor/scale


class ScaledVarianceDDPMScheduler(DDPMScheduler):
    # the arguments below are taken directly from DDPMScheduler's documentation, we want to keep all of them using the default values, and then add in our gamma scale factor
    def __init__(
        self,
        gamma_scale: float = 1.1,  # we define our gamma as a new parameter to the class
        noise_start: float = 0.34, # the is the noise band of dodson et al's t=100-350 skip window
        noise_end: float = 1.595,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: typing.Literal['linear', 'scaled_linear', 'squaredcos_cap_v2', 'sigmoid'] = 'linear',
        trained_betas: np.ndarray | list[float] | None = None,
        variance_type: typing.Literal['fixed_small', 'fixed_small_log', 'fixed_large', 'fixed_large_log', 'learned', 'learned_range'] = 'fixed_small',
        clip_sample: bool = True,
        prediction_type: typing.Literal['epsilon', 'sample', 'v_prediction'] = 'epsilon',
        thresholding: bool = False,
        dynamic_thresholding_ratio: float = 0.995,
        clip_sample_range: float = 1.0,
        sample_max_value: float = 1.0,
        timestep_spacing: typing.Literal['linspace', 'leading', 'trailing'] = 'leading',
        steps_offset: int = 0,
        rescale_betas_zero_snr: bool = False,
    ):
        super().__init__(
            num_train_timesteps=num_train_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            beta_schedule=beta_schedule,
            trained_betas=trained_betas,
            variance_type=variance_type,
            clip_sample=clip_sample,
            prediction_type=prediction_type,
            thresholding=thresholding,
            dynamic_thresholding_ratio=dynamic_thresholding_ratio,
            clip_sample_range=clip_sample_range,
            sample_max_value=sample_max_value,
            timestep_spacing=timestep_spacing,
            steps_offset=steps_offset,
            rescale_betas_zero_snr=rescale_betas_zero_snr)

        self.gamma_scale = gamma_scale
        self.noise_start = noise_start
        self.noise_end = noise_end

    # we define our own step function that will scale the variance with gamma, the same function signature as the original step function from DDPMScheduler
    def step(
        self,
        model_output: torch.Tensor,
        timestep: int,
        sample: torch.Tensor,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ):

        # do we want to maybe just keep fixed_small? since we ran all of our baselines on that

        # original code with the variance part * self.gamma_scale(sigma, noise_start, noise_end, scale)
        t = timestep

        prev_t = self.previous_timestep(t)

        if model_output.shape[1] == sample.shape[1] * 2 and self.variance_type in [
            "learned",
            "learned_range",
        ]:
            model_output, predicted_variance = torch.split(model_output, sample.shape[1], dim=1)
        else:
            predicted_variance = None

        # 1. compute alphas, betas
        alpha_prod_t = self.alphas_cumprod[t]
        alpha_prod_t_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else self.one
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        current_alpha_t = alpha_prod_t / alpha_prod_t_prev
        current_beta_t = 1 - current_alpha_t

        # 2. compute predicted original sample from predicted noise also called
        # "predicted x_0" of formula (15) from https://huggingface.co/papers/2006.11239
        if self.config.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
        elif self.config.prediction_type == "sample":
            pred_original_sample = model_output
        elif self.config.prediction_type == "v_prediction":
            pred_original_sample = (alpha_prod_t**0.5) * sample - (beta_prod_t**0.5) * model_output
        else:
            raise ValueError(
                f"prediction_type given as {self.config.prediction_type} must be one of `epsilon`, `sample` or"
                " `v_prediction`  for the DDPMScheduler."
            )

        # 3. Clip or threshold "predicted x_0"
        if self.config.thresholding:
            pred_original_sample = self._threshold_sample(pred_original_sample)
        elif self.config.clip_sample:
            pred_original_sample = pred_original_sample.clamp(
                -self.config.clip_sample_range, self.config.clip_sample_range
            )

        # 4. Compute coefficients for pred_original_sample x_0 and current sample x_t
        # See formula (7) from https://huggingface.co/papers/2006.11239
        pred_original_sample_coeff = (alpha_prod_t_prev ** (0.5) * current_beta_t) / beta_prod_t
        current_sample_coeff = current_alpha_t ** (0.5) * beta_prod_t_prev / beta_prod_t

        # 5. Compute predicted previous sample µ_t
        # See formula (7) from https://huggingface.co/papers/2006.11239
        pred_prev_sample = pred_original_sample_coeff * pred_original_sample + current_sample_coeff * sample

        # 6. Add noise
        variance = 0
        if t > 0:
            device = model_output.device
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=device,
                dtype=model_output.dtype,
            )
            if self.variance_type == "fixed_small_log":
                variance = self._get_variance(t, predicted_variance=predicted_variance) * variance_noise
            elif self.variance_type == "learned_range":
                variance = self._get_variance(t, predicted_variance=predicted_variance)
                variance = torch.exp(0.5 * variance) * variance_noise
            else:
                variance = (self._get_variance(t, predicted_variance=predicted_variance) ** 0.5) * variance_noise

        # need to compute the current sigma so determine the gamma scale
        sigma = torch.sqrt((1 - alpha_prod_t) / alpha_prod_t)
        pred_prev_sample = pred_prev_sample + variance * gamma(sigma=sigma, noise_start=self.noise_start, noise_end=self.noise_end, scale=self.gamma_scale)

        if not return_dict:
            return (
                pred_prev_sample,
                pred_original_sample,
            )

        return DDPMSchedulerOutput(prev_sample=pred_prev_sample, pred_original_sample=pred_original_sample)



def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def load_subset(npz, subset):
    d = np.load(npz)
    idx = json.load(open(subset))["indices"]
    return d["train_images"][idx], d["train_labels"][idx, 0]


def to_tensor(images):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
    return F.pad(x, (2, 2, 2, 2), value=-1)


def to_uint8(x):
    x = x[:, :, 2:30, 2:30]
    return ((x + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()


def make_model(base=64):
    return UNet2DModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(base, base * 2, base * 2, base * 2),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=NUM_CLASSES,
    )


def make_scheduler(schedule, gamma=None):
    gamma = 1.0 if gamma is None else gamma
    if schedule.startswith("compress"):
        noise_start, noise_end, spike_type, scale = SCHEDULES[schedule]
        return ScaledVarianceDDPMScheduler(num_train_timesteps=1000, gamma_scale=gamma, trained_betas=custom_beta(noise_start, noise_end, spike_type, scale).numpy())
    return ScaledVarianceDDPMScheduler(num_train_timesteps=1000, gamma_scale=gamma, beta_schedule=SCHEDULES[schedule])


def save_grid(images, labels, path, per_class=8):
    rows = []
    for c in range(NUM_CLASSES):
        imgs = list(images[labels == c][:per_class])
        imgs += [np.zeros_like(images[0])] * (per_class - len(imgs))
        rows.append(np.concatenate(imgs, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).resize(
        (per_class * 28 * 3, NUM_CLASSES * 28 * 3), Image.NEAREST
    ).save(path)
