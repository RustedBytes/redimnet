//! The model configuration stored in a ReDimNet2 checkpoint (`model_config`).
//!
//! Field names and defaults follow `ReDimNet2Wrap.__init__` in the reference implementation,
//! so a checkpoint that leaves a field out gets the same value PyTorch would give it.

use serde::{Deserialize, Serialize};

use crate::{Error, Result};

/// One entry of `stages_setup`:
/// `((freq_stride, time_stride), num_blocks, conv_exp, kernel_sizes, att_block_red)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageSetup(
    /// `(freq_stride, time_stride)` of the stage's strided convolution.
    pub (usize, usize),
    /// Number of 2D blocks.
    pub usize,
    /// Channel expansion of the 2D blocks (may be fractional, e.g. 0.75).
    pub f64,
    /// Kernel sizes of the 2D blocks (only used by ConvNeXt-like 2D blocks).
    pub Vec<(usize, usize)>,
    /// Reduction of the 1D time-context block (`None`: no 1D block).
    pub Option<usize>,
);

impl StageSetup {
    /// Frequency stride.
    pub fn freq_stride(&self) -> usize {
        self.0.0
    }
    /// Time stride (relative to the previous stage).
    pub fn time_stride(&self) -> usize {
        self.0.1
    }
    /// Number of 2D blocks.
    pub fn num_blocks(&self) -> usize {
        self.1
    }
    /// Channel expansion of the 2D blocks.
    pub fn conv_exp(&self) -> f64 {
        self.2
    }
    /// Reduction factor of the 1D block, if any.
    pub fn att_block_red(&self) -> Option<usize> {
        self.4
    }
}

/// `agg_gnorm`: `False`, `True` (one group per channel of the 2D map) or a group count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum AggGnorm {
    /// `True` / `False`.
    Bool(bool),
    /// An explicit number of groups (`<= 0` disables it).
    Groups(i64),
}

impl Default for AggGnorm {
    fn default() -> Self {
        Self::Bool(false)
    }
}

/// Parameters of the spectrogram front end (`spec_params`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecParams {
    /// Pre-emphasis filter (coefficient 0.97).
    pub do_preemph: bool,
    /// Zero-mean, unit-variance normalisation of the waveform.
    pub norm_signal: bool,
    /// SpecAugment (training only, ignored here).
    pub do_spec_aug: bool,
    /// Sample rate the model expects.
    pub sample_rate: usize,
    /// FFT size.
    pub n_fft: usize,
    /// Window length in samples.
    pub win_length: usize,
    /// Lowest mel band edge, Hz.
    pub f_min: f64,
    /// Highest mel band edge, Hz.
    pub f_max: f64,
}

impl Default for SpecParams {
    fn default() -> Self {
        Self {
            do_preemph: true,
            norm_signal: true,
            do_spec_aug: false,
            sample_rate: 16000,
            n_fft: 512,
            win_length: 400,
            f_min: 20.0,
            f_max: 7600.0,
        }
    }
}

/// Optional keyword arguments of the 1D transformer layers (`att_dos`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AttOptions {
    /// Feed-forward activation (default `gelu_new`).
    pub act: Option<String>,
    /// LayerNorm epsilon (default 1e-6).
    pub ln_eps: Option<f64>,
}

/// The `model_config` of a ReDimNet2 checkpoint (arguments of `ReDimNet2Wrap`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[allow(non_snake_case)]
pub struct ModelConfig {
    /// Number of mel bins.
    pub F: usize,
    /// Base channel count.
    pub C: usize,
    /// `none`, `full` or `only_1d` (only `none` is supported).
    pub causal: Causal,
    /// Input channels of the spectrogram (1).
    pub spec_in_channels: usize,
    /// Channels of the optional head convolution.
    pub out_channels: Option<usize>,
    /// Type of the 1D blocks (`conv+att`, ...).
    pub block_1d_type: String,
    /// Type of the 2D blocks (`basic_resnet`, ...).
    pub block_2d_type: String,
    /// Grouped strided convolutions.
    pub compress_tconvs: bool,
    /// Return the final map as 2D (`[C, F, T]`) instead of 1D.
    pub return_2d_output: bool,
    /// Learned frequency embeddings (not supported).
    pub use_freq_pos_enc: bool,
    /// `NC`: per-channel aggregation weights (the only working option upstream).
    pub fm_weigthing_type: String,
    /// The stages of the backbone.
    pub stages_setup: Vec<StageSetup>,
    /// Group divisor of the 2D blocks (1: depthwise).
    pub group_divisor: Option<usize>,
    /// Separate aggregation of the 2D and 1D outputs of a stage.
    pub dual_agg: bool,
    /// GroupNorm after each aggregated output.
    pub agg_gnorm: AggGnorm,
    /// Options of the transformer layers.
    pub att_dos: Option<AttOptions>,
    /// Dimension of the speaker embedding.
    pub embed_dim: usize,
    /// Hop length in samples.
    pub hop_length: usize,
    /// Pooling (`ASTP`).
    pub pooling_func: String,
    /// Samples of zero padding appended to the waveform.
    pub pad_right_samples: Option<usize>,
    /// Frames dropped from the start of the map before pooling.
    pub before_pool_offset: Option<usize>,
    /// Front end (`tf` / `tf_mel`).
    pub feat_type: String,
    /// Global context in the attentive pooling.
    pub global_context_att: bool,
    /// BatchNorm after the embedding layer.
    pub emb_bn: bool,
    /// Front end parameters.
    pub spec_params: SpecParams,
}

/// `causal` may be stored as a string (`"none"`) or, in old configs, as a boolean.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Causal {
    /// `True` / `False`.
    Bool(bool),
    /// `"none"`, `"full"`, `"only_1d"`.
    Mode(String),
}

impl Causal {
    fn is_none(&self) -> bool {
        match self {
            Causal::Bool(b) => !b,
            Causal::Mode(m) => m == "none",
        }
    }
}

fn default_stages() -> Vec<StageSetup> {
    let s = |sf, st, nb, exp| StageSetup((sf, st), nb, exp, vec![(3, 3)], Some(24));
    vec![
        s(1, 1, 2, 4.0),
        s(2, 1, 3, 3.0),
        s(1, 2, 4, 2.0),
        s(2, 1, 5, 1.0),
        s(1, 2, 4, 1.0),
        s(2, 1, 3, 1.0),
    ]
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            F: 72,
            C: 24,
            causal: Causal::Mode("none".into()),
            spec_in_channels: 1,
            out_channels: None,
            block_1d_type: "conv+att".into(),
            block_2d_type: "basic_resnet".into(),
            compress_tconvs: true,
            return_2d_output: false,
            use_freq_pos_enc: false,
            fm_weigthing_type: "NC".into(),
            stages_setup: default_stages(),
            group_divisor: Some(1),
            dual_agg: false,
            agg_gnorm: AggGnorm::default(),
            att_dos: None,
            embed_dim: 192,
            hop_length: 160,
            pooling_func: "ASTP".into(),
            pad_right_samples: None,
            before_pool_offset: None,
            feat_type: "pt".into(),
            global_context_att: true,
            emb_bn: false,
            spec_params: SpecParams::default(),
        }
    }
}

/// The 1D block variants this crate implements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Block1dKind {
    /// Four ConvNeXt-like blocks (kernels 7, 19, 31, 59) and a transformer layer.
    ConvAtt,
    /// Depthwise positional convolution and a transformer layer (`att`).
    Att,
    /// Four ConvNeXt-like blocks with kernels [7, 15, 31] each.
    Conv,
    /// Pointwise MLP.
    Fc,
}

impl ModelConfig {
    /// Reads `model_config` from a PyTorch checkpoint.
    pub fn from_pytorch(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use burn_store::pytorch_reader::{PickleValue, PytorchReader};
        fn to_json(v: PickleValue) -> serde_json::Value {
            use serde_json::Value;
            match v {
                PickleValue::None | PickleValue::Unsupported(_) | PickleValue::Bytes(_) => {
                    Value::Null
                }
                PickleValue::Bool(b) => Value::Bool(b),
                PickleValue::Int(i) => Value::from(i),
                PickleValue::Float(f) => Value::from(f),
                PickleValue::String(s) => Value::String(s),
                PickleValue::List(l) => Value::Array(l.into_iter().map(to_json).collect()),
                PickleValue::Dict(d) => {
                    Value::Object(d.into_iter().map(|(k, v)| (k, to_json(v))).collect())
                }
            }
        }
        let path = path.as_ref();
        let value = PytorchReader::read_pickle_data(path, Some("model_config"))
            .map_err(|e| Error::Checkpoint(format!("{}: model_config: {e}", path.display())))?;
        serde_json::from_value(to_json(value))
            .map_err(|e| Error::Checkpoint(format!("{}: model_config: {e}", path.display())))
    }

    /// Total time stride of the backbone (product of the per-stage time strides).
    pub fn time_stride(&self) -> usize {
        self.stages_setup.iter().map(|s| s.time_stride()).product()
    }

    /// Total frequency stride of the backbone.
    pub fn freq_stride(&self) -> usize {
        self.stages_setup.iter().map(|s| s.freq_stride()).product()
    }

    /// Number of groups of the aggregation GroupNorms (0: none).
    pub(crate) fn agg_gnorm_groups(&self) -> Result<usize> {
        let groups = match self.agg_gnorm {
            AggGnorm::Bool(false) => return Ok(0),
            AggGnorm::Bool(true) => self.C,
            AggGnorm::Groups(g) if g <= 0 => return Ok(0),
            AggGnorm::Groups(g) => g as usize,
        };
        if !(self.C * self.F).is_multiple_of(groups) {
            return Err(Error::Config(format!(
                "agg_gnorm groups={groups} must divide C*F={}",
                self.C * self.F
            )));
        }
        Ok(groups)
    }

    pub(crate) fn block_1d_kind(&self) -> Result<Block1dKind> {
        match self.block_1d_type.as_str() {
            "conv+att" => Ok(Block1dKind::ConvAtt),
            "att" => Ok(Block1dKind::Att),
            "conv" => Ok(Block1dKind::Conv),
            "fc" => Ok(Block1dKind::Fc),
            other => Err(Error::Unsupported(format!("block_1d_type {other:?}"))),
        }
    }

    /// Checks that every option is one this crate implements.
    pub fn validate(&self) -> Result<()> {
        let unsupported = |what: String| Err(Error::Unsupported(what));
        if !self.causal.is_none() {
            return unsupported(format!("causal={:?}", self.causal));
        }
        if self.spec_in_channels != 1 {
            return unsupported(format!("spec_in_channels={}", self.spec_in_channels));
        }
        self.block_1d_kind()?;
        if self.block_2d_type != "basic_resnet" {
            return unsupported(format!("block_2d_type {:?}", self.block_2d_type));
        }
        if self.use_freq_pos_enc {
            return unsupported("use_freq_pos_enc=True".into());
        }
        if self.fm_weigthing_type != "NC" {
            return unsupported(format!("fm_weigthing_type {:?}", self.fm_weigthing_type));
        }
        if self.group_divisor != Some(1) {
            return unsupported(format!("group_divisor={:?}", self.group_divisor));
        }
        if !matches!(self.feat_type.as_str(), "tf" | "tf_mel") {
            return unsupported(format!(
                "feat_type {:?} (only the TF mel front end, used by every released model)",
                self.feat_type
            ));
        }
        if self.pooling_func != "ASTP" {
            return unsupported(format!("pooling_func {:?}", self.pooling_func));
        }
        if let Some(act) = self.att_dos.as_ref().and_then(|a| a.act.as_ref())
            && !matches!(act.as_str(), "gelu_new" | "gelu" | "relu" | "gelu_fast")
        {
            return unsupported(format!("att_dos.act {act:?}"));
        }
        self.agg_gnorm_groups()?;
        let mut f = self.F;
        for (i, stage) in self.stages_setup.iter().enumerate() {
            let sf = stage.freq_stride();
            if sf == 0 || stage.time_stride() == 0 || !f.is_multiple_of(sf) {
                return Err(Error::Config(format!(
                    "stage {i}: frequency size {f} is not divisible by stride {sf}"
                )));
            }
            f /= sf;
            if let Some(red) = stage.att_block_red() {
                let h = self.C * self.F / red;
                if red == 0 || h == 0 || (self.block_1d_kind()? != Block1dKind::Fc && h % 4 != 0) {
                    return Err(Error::Config(format!(
                        "stage {i}: hidden size C*F/{red}={h} is not a multiple of 4 heads"
                    )));
                }
            }
        }
        Ok(())
    }
}
