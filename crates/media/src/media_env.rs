//! The media engine's Python packages — one resolve, versions proven to work together (torch 2.9.1 cu128
//! has Blackwell kernels). Data. Pure.

pub const TORCH_INDEX: &str = "https://download.pytorch.org/whl/cu128";

/// Resolved together, in one command, so nothing overwrites torch's CUDA build.
pub const PACKAGES: &[&str] = &[
    "torch==2.9.1",
    "torchvision==0.24.1",
    "torchaudio==2.9.1",
    // torch 2.9.1's kernels: 0.16 falls back to eager (no float8 headroom)
    "torchao==0.15.0",
    // LoRAs (diffusers' PEFT backend); the engine relaxes its torchao check
    "peft>=0.21,<0.22",
    // LTX-2's prompt encoder ships as a GGUF
    "gguf>=0.10",
    // a commit, not a release: the first with QwenImage21Pipeline
    "diffusers @ git+https://github.com/huggingface/diffusers@e0118ade2f60234c41bacf40330a7e2f61108849",
    // 5.17: the first with Qwen3-VL (Qwen-Image 2.1's prompt encoder); later 5.x break XTTS's generation
    // (attention_mask comes back None)
    "transformers==5.17.0",
    "accelerate",
    "safetensors",
    "sentencepiece",
    "protobuf",
    "pillow",
    "numpy",
    "einops",
    "ftfy",
    "scipy",
    "soundfile",
    "librosa",
    "pyloudnorm",
    "omegaconf",
    "imageio",
    "imageio-ffmpeg", // its own ffmpeg: no system dependency
    "av",
    "opencv-python-headless<5",
    // XTTS: torchcodec's cu128 build, and the NPP library it links
    "coqui-tts[codec]==0.27.5",
    "torchcodec==0.9.1",
    "nvidia-npp-cu12",
    // MMAudio's runtime imports (its package goes in without its pins, below)
    "open-clip-torch>=2.29",
    "timm",
    "torchdiffeq",
    "colorlog",
    // Chatterbox's runtime imports; Perth at the commit without pkg_resources
    "onnx",
    "conformer==0.3.2",
    "pykakasi",
    "spacy-pkuseg",
    "resemble-perth @ git+https://github.com/resemble-ai/Perth@ff1c8ac55a976971245cdd53c18d6131ca00d993",
    // ComfyUI (COMFY below): its requirements at that release
    "comfyui-frontend-package==1.52.7",
    "comfyui-workflow-templates==0.11.66",
    "comfyui-embedded-docs==0.5.12",
    "comfy-kitchen==0.2.35",
    "comfy-aimdo==0.5.5",
    "torchsde",
    "aiohttp>=3.11.8",
    "yarl>=1.18.0",
    "pyyaml",
    "tqdm",
    "psutil",
    "alembic",
    "SQLAlchemy>=2.0.0",
    "filelock",
    "requests",
    "simpleeval>=1.0.0",
    "blake3",
    "kornia>=0.7.1",
    "spandrel",
    "pydantic~=2.0",
    "pydantic-settings~=2.0",
];

macro_rules! comfy {
    () => {
        "0.37.0"
    };
}

/// ComfyUI, pinned to a release: a push upstream never changes a render.
pub const COMFY: &str = comfy!();
pub const COMFY_TARBALL: &str =
    concat!("https://github.com/Comfy-Org/ComfyUI/archive/refs/tags/v", comfy!(), ".tar.gz");

/// Installed after, with --no-deps: their metadata pins versions the set above moved past (Chatterbox:
/// torch 2.6; MMAudio: numpy < 2.1).
pub const NO_DEPS: &[&str] = &[
    "mmaudio @ git+https://github.com/hkchengrex/MMAudio@974010a026c731054592d8f777218bd9d85a6c24",
    "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox@5de7a54aa4e5e2baadb0182dde554908b48b85c2",
    "s3tokenizer==0.3.0",
];

/// Written into the venv once installed; a different set reinstalls.
pub fn marker() -> String {
    let all: Vec<&str> = [TORCH_INDEX]
        .into_iter()
        .chain(PACKAGES.iter().copied())
        .chain(["--no-deps"])
        .chain(NO_DEPS.iter().copied())
        .chain([COMFY])
        .collect();
    serde_json::to_string(&all).expect("strings serialize")
}
