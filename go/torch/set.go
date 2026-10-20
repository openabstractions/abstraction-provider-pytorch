package torch

import (
	_ "embed"
	"errors"
	"fmt"
	"github.com/openabstractions/abstraction-provider-kit/go/modeloffers"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/openabstractions/abstraction-facade/go/abstraction/facade/registration"
	"github.com/openabstractions/abstraction-provider-kit/go/sdcpp"
	"github.com/openabstractions/abstraction-provider-kit/go/videoparams"
)

// torchReview is the security review of the PyTorch-on-ROCm stack the OA
// PyTorch engine runs on (CONTRACT.md PYTORCH-T1).
const torchReview = "research/security-reviews/pytorch-rocm-windows-2.11.0-rocm7.13.0.md"

// Roles of a Hummingbird-XT PyTorch set's files, as the engine script names
// them in its load message.
const (
	torchRoleTransformer      = "transformer"
	torchRoleTurboVAED        = "turbovaed"
	torchRoleWanVAE           = "wan-vae"
	torchRoleTokenizer        = "tokenizer"
	torchRoleTokenizerConfig  = "tokenizer-config"
	torchRoleTokenizerSpecial = "tokenizer-special"
	torchRoleTokenizerSpiece  = "tokenizer-spiece"
)

// The inference profiles a PyTorch model set serves.
const (
	torchProfileVideo = "video"
	torchProfileImage = "image"
)

// A TorchSourceFile is one file of AMD's reviewed Hummingbird-XT source the
// engine runs, by the module name the engine imports it as and its path
// below the source folder, pinned by size and SHA-256 (its Git blob at the
// reviewed commit was checked when it was fetched).
type TorchSourceFile struct {
	Module string
	Path   string
	Size   int64
	SHA256 string
}

// A TorchPreset is the generation preset the provider sends the engine:
// for a video set AMD's timestep table, flow shift, guidance and MoE
// boundary; for an image set the step count and guidance; and the rate and
// size a request of rate zero and size auto gets.
type TorchPreset struct {
	Timesteps []int
	Shift     float64
	Guidance  float64
	Boundary  float64
	// Steps is an image set's denoising step count.
	Steps  int
	FPS    int
	Width  int
	Height int
}

// A TorchBeside is what two model sets resident in one engine process
// measured together: the other set, the option of that set the figures
// depend on, the device memory reserved by that option's value, and the
// process's peak commit with a margin (PYTORCH-T10).
type TorchBeside struct {
	Set    string
	Option string
	Lease  map[string]int64
	Commit uint64
}

// A TorchOption is one model-set option a person may choose with
// --video-model-option NAME=VALUE: its allowed values, the first the
// default.
type TorchOption struct {
	Name   string
	Values []string
}

// A TorchModelSet is one model set the OA PyTorch engine serves as data: the
// name callers ask for, its files by role, the source the engine runs, the
// preset and bounds, and the lease and commit limit measured for it
// (CONTRACT.md PYTORCH-T2, T5).
type TorchModelSet struct {
	Name   string
	Review string
	// Profile is the inference profile the set serves: video or image.
	Profile string
	// Files are the set's model files; the first is its main weights,
	// whose source repository names the set.
	Files  []VideoModelFile
	Source []TorchSourceFile
	Preset TorchPreset
	// Sizes, MaxFrames and MaxFPS bound a caller's request.
	Sizes     [][2]int
	MaxFrames int
	MaxFPS    int
	// FirstFrame is how the set takes a caller's first frame.
	FirstFrame FirstFrameUse
	UsePolicy  UsePolicy
	// Lease is the device memory the set holds while resident, in bytes:
	// the measured peak reserved with every option the set allows.
	Lease int64
	// Commit is the engine job's per-process memory limit on Windows, in
	// bytes: the measured peak commit with a margin.
	Commit uint64
	// Options are the choices a person may make for the set.
	Options []TorchOption
	// StepShare is the percent of a video's progress the denoising steps
	// fill per decode precision; the decode fills the rest. An image set's
	// share is keyed "".
	StepShare map[string]int
	// Beside are the measured figures of this set and another resident in
	// the same engine process.
	Beside []TorchBeside
	// Timings are measured runs of the set's preset, each with the graphics
	// family of the computer that measured it.
	Timings []TorchTiming
}

// TorchTiming is one measured run: the image size, the seconds it took,
// load included, and the graphics family (gpufamily) it ran on.
type TorchTiming struct {
	Width, Height int
	Seconds       int64
	Family        string
}

// amdUsePolicy is AMD's Responsible AI Use Policy, which travels with the
// Hummingbird-XT weights under the Open RAIL-MS licence.
var amdUsePolicy = UsePolicy{Name: "AMD Responsible AI Use Policy", License: "Open RAIL-MS",
	URL: "https://github.com/AMD-AGI/HummingbirdXT/blob/929e90a26c2d023c89f4428aa43869c88817a55e/NOTICES"}

// gibTenths is n tenths of a GiB, the unit the research harness measured
// (torch.cuda.max_memory_reserved / 2**30).
func gibTenths(n int64) int64 { return n * (1 << 30) / 10 }

// TorchModelSets are the reviewed PyTorch model sets, by name.
var TorchModelSets = []TorchModelSet{HummingbirdXTI2VTorch, Flux2Klein4BTorch, Flux2Klein4BCompactTorch, ZImageTurboTorch}

// TorchImageSets are the image sets the package offers, in the order its
// models.json lists them.
func TorchImageSets() []TorchModelSet {
	doc, err := modeloffers.DecodeFiles(imageOffersJSON, imageOfferDetailsJSON)
	if err != nil {
		return nil
	}
	var out []TorchModelSet
	for _, offer := range doc.Offers {
		if set, ok := TorchModelSetNamed(offer.Model); ok && set.Profile == torchProfileImage {
			out = append(out, set)
		}
	}
	return out
}

// TorchModelSetNamed is the set of TorchModelSets named name.
func TorchModelSetNamed(name string) (TorchModelSet, bool) {
	for _, s := range TorchModelSets {
		if s.Name == name {
			return s, true
		}
	}
	return TorchModelSet{}, false
}

// HummingbirdXTI2VTorch is AMD's Hummingbird-XT image to video with its own
// TurboVAED decoder on PyTorch for ROCm, as measured in
// research/live-runs/2026-10-01-rocm.md: the i2v transformer
// and TurboVAED where ASUS's AI store keeps them, the Wan 2.2 VAE and umT5
// encoder from Wan-AI's own Diffusers safetensors, and the umT5 tokenizer
// from amd/HummingbirdXT, each by SHA-256 (research/security-reviews/
// hummingbird-xt-i2v-files.md, pytorch-rocm-windows-2.11.0-rocm7.13.0.md).
var HummingbirdXTI2VTorch = TorchModelSet{
	Name:    "hummingbird-xt-i2v",
	Review:  torchReview,
	Profile: torchProfileVideo,
	// AMD's infer/run_i2v.sh at 929e90a2: timesteps 1000, 750 and 500 at
	// shift 10, guidance 1, boundary 0.875; the reviewed 512x512 preset.
	Preset:     TorchPreset{Timesteps: []int{1000, 750, 500}, Shift: 10, Guidance: 1, Boundary: 0.875, FPS: 16, Width: 512, Height: 512},
	Sizes:      [][2]int{{512, 512}},
	MaxFrames:  81,
	MaxFPS:     16,
	FirstFrame: FirstFrameRequired,
	UsePolicy:  amdUsePolicy,
	// The diagnostic rerun of 2026-10-02 (feedback/gpu-runs-2026-10-02.md
	// item 22) reserved 31.51 GB (31,509,708,800 bytes) at 512x512x81 with
	// AMD's F32 decode, above the 29.3 GiB run c'' measured; the lease is
	// that peak with about 5 percent above it. The BF16 decode peaked lower
	// (run B2, 24.3 GiB allocated against 26.3 to 26.5 with F32).
	Lease: gibTenths(310),
	// Run c'': 32.7 GiB peak process commit, with about 30 percent above it.
	Commit:  43 << 30,
	Options: []TorchOption{{Name: "decode-dtype", Values: []string{"f32", "bf16"}}},
	// Run c'' (F32 decode): 17.5 s for three steps, 19 s decode; run B2
	// (BF16): 16.5 s steps, 5.2 s decode.
	StepShare: map[string]int{"f32": 48, "bf16": 76},
	Files: []VideoModelFile{
		{Name: "diffusion_pytorch_model_i2v.safetensors", Role: torchRoleTransformer, Size: 9999659672,
			SHA256: "6937e10a78a130d5f3a4d44705db476d98af5932b3cad1e011180294ca2b8291",
			Source: "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"hummingbird/HM_2.2_5B/transformer_20251218/diffusion_pytorch_model_i2v.safetensors"}},
		{Name: "turbovaed-wan22_v1_tiling_16_12.safetensors", Role: torchRoleTurboVAED, Size: 152049060,
			SHA256: "04be976c369c5ce0d48cbe6685244fdb40fc42a23594d7c3c4470c5610b5d09f",
			Source: "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"hummingbird/vae_decoder/wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors",
				"vae/wan22_v1_tiling_16_12/diffusion_pytorch_model.safetensors"}},
		{Name: "wan2.2-vae-diffusers.safetensors", Role: torchRoleWanVAE, Size: 2818777808,
			SHA256: "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b",
			Source: "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers", Revision: "b8fff7315c768468a5333511427288870b2e9635", License: "Apache-2.0",
			Locators: []string{"wan-diffusers/vae/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors"}},
		{Name: "model-00001-of-00003.safetensors", Role: "umt5-1", Size: 4935812536,
			SHA256: "a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58",
			Source: "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers", Revision: "b8fff7315c768468a5333511427288870b2e9635", License: "Apache-2.0",
			Locators: []string{"wan-diffusers/text_encoder/model-00001-of-00003.safetensors", "text_encoder/model-00001-of-00003.safetensors"}},
		{Name: "model-00002-of-00003.safetensors", Role: "umt5-2", Size: 4983103192,
			SHA256: "d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7",
			Source: "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers", Revision: "b8fff7315c768468a5333511427288870b2e9635", License: "Apache-2.0",
			Locators: []string{"wan-diffusers/text_encoder/model-00002-of-00003.safetensors", "text_encoder/model-00002-of-00003.safetensors"}},
		{Name: "model-00003-of-00003.safetensors", Role: "umt5-3", Size: 1442935480,
			SHA256: "0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f",
			Source: "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers", Revision: "b8fff7315c768468a5333511427288870b2e9635", License: "Apache-2.0",
			Locators: []string{"wan-diffusers/text_encoder/model-00003-of-00003.safetensors", "text_encoder/model-00003-of-00003.safetensors"}},
		// The umT5 tokenizer amd/HummingbirdXT ships beside its transformer
		// (hm_2.2_5B/google/umt5-xxl); the four files lie in one folder.
		{Name: "tokenizer.json", Role: torchRoleTokenizer, Size: 16837417,
			SHA256: "6e197b4d3dbd71da14b4eb255f4fa91c9c1f2068b20a2de2472967ca3d22602b",
			Source: "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"umt5-xxl/tokenizer.json", "hummingbird/umt5-xxl/tokenizer.json", "hm_2.2_5B/google/umt5-xxl/tokenizer.json"}},
		{Name: "tokenizer_config.json", Role: torchRoleTokenizerConfig, Size: 61728,
			SHA256:      "ed9a3a8b0faa71a70a32847e0435fe036e6e112d4df4edb7bb48a921e344dc05",
			GitBlobSHA1: "4e1cc1cd85599ce0b47fd0a746af188fe4043ff2",
			Source:      "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"umt5-xxl/tokenizer_config.json", "hummingbird/umt5-xxl/tokenizer_config.json", "hm_2.2_5B/google/umt5-xxl/tokenizer_config.json"}},
		{Name: "special_tokens_map.json", Role: torchRoleTokenizerSpecial, Size: 6623,
			SHA256:      "7b8a9f5040adb67b5805abdfd42c1f8d0f3d0e711f10726580eb3789cd0ad61d",
			GitBlobSHA1: "14855e7052ffbb595057dfd791d293c1c940db2c",
			Source:      "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"umt5-xxl/special_tokens_map.json", "hummingbird/umt5-xxl/special_tokens_map.json", "hm_2.2_5B/google/umt5-xxl/special_tokens_map.json"}},
		{Name: "spiece.model", Role: torchRoleTokenizerSpiece, Size: 4548313,
			SHA256: "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458",
			Source: "https://huggingface.co/amd/HummingbirdXT", Revision: "4d3bd2e3a8c96a189ed158ab74b575ec6a424d2c", License: "Apache-2.0",
			Locators: []string{"umt5-xxl/spiece.model", "hummingbird/umt5-xxl/spiece.model", "hm_2.2_5B/google/umt5-xxl/spiece.model"}},
	},
	// AMD-AGI/HummingbirdXT at 929e90a26c2d023c89f4428aa43869c88817a55e,
	// infer/, fetched as GitHub's tarball of that commit with every file's Git
	// blob checked (the review's fetch_source.py; the stack review's artifact table).
	Source: []TorchSourceFile{
		{Module: "videox_fun.models.attention", Path: "videox_fun/models/attention.py", Size: 5434,
			SHA256: "ae19397021c50cd41be562cf328afeb832e5e8c28decbf2645b34cd631a43e44"},
		{Module: "videox_fun.models.wan22_turbo", Path: "videox_fun/models/wan22_turbo.py", Size: 37656,
			SHA256: "a29e4ada3add255375f34736f51a2c0f0e74604df6330b377fe69c4b92d97ef5"},
		{Module: "videox_fun.models.wan_vae3_8", Path: "videox_fun/models/wan_vae3_8.py", Size: 33508,
			SHA256: "da7f43705b3c0c89f4c3f9d4e20427a970d3865a4ccdd81ba62f508cde95c94d"},
		{Module: "videox_fun.models.wan_text_encoder", Path: "videox_fun/models/wan_text_encoder.py", Size: 15426,
			SHA256: "c01aa669ebd1fe43eb04f22f765458b641ee5d3f72e5ec7f683bef6e96b7a3c7"},
		{Module: "videox_fun.utils.fm_solvers", Path: "videox_fun/utils/fm_solvers.py", Size: 40228,
			SHA256: "f083ac101adc628c68e156a8a8cbc705020793d76d981b172dcacf33e73f43eb"},
		{Module: "videox_fun.utils.fm_solvers_unipc", Path: "videox_fun/utils/fm_solvers_unipc.py", Size: 32644,
			SHA256: "54c58e557d0f7dfaf118546aa6a8637ce1a006c88f66e9141870ebc157627935"},
		{Module: "videox_fun.pipeline.pipeline_wan2_2_ti2v", Path: "videox_fun/pipeline/pipeline_wan2_2_ti2v.py", Size: 40870,
			SHA256: "7085aad68b6b6c6d56b5376431796e66b322a201dd1e585240802733c332d3ba"},
		{Module: "autoencoder_kl_turbo_vaed_ours_wan22", Path: "examples/wan2.2/autoencoder_kl_turbo_vaed_ours_wan22.py", Size: 61943,
			SHA256: "cfce4db251f02645db70bd067b54378025b139b1e3a6357fa42ef48b2ecdb9ca"},
	},
}

// Roles of a FLUX.2 [klein] set's files, as the engine script names them in
// its load message.
const (
	torchRoleFluxTransformer = "flux-transformer"
	torchRoleFluxVAE         = "flux-vae"
	torchRoleQwen3           = "qwen3"
)

const (
	fluxKleinModel        = "flux2-klein-4b"
	fluxKleinCompactModel = "flux2-klein-4b-compact"
	zImageModel           = "z-image-turbo"
)

//go:embed models.json
var imageOffersJSON []byte

//go:embed model-details.json
var imageOfferDetailsJSON []byte

// These Git blob IDs are the additional publisher checks for tokenizer files
// whose SHA-256 was recorded after the Git blob matched.
var imageTokenizerGitBlobs = map[string]string{
	"qwen3-tokenizer":         "",
	"qwen3-tokenizer-config":  "ddaf69808214a44fdd26d3785b66c1367c78277a",
	"qwen3-tokenizer-special": "ac23c0aaa2434523c494330aeb79c58395378103",
	"qwen3-tokenizer-added":   "b54f9135e44c1e81047e8d05cb027af8bc039eed",
	"qwen3-chat-template":     "01be9b307daa2d425f7c168c9fb145a286e0afb4",
	"qwen3-vocab":             "4783fe10ac3adce15ac8f358ef5462739852c569",
	"qwen3-merges":            "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
}

var imageOfferFiles = decodeImageOfferFiles()

func decodeImageOfferFiles() map[string][]VideoModelFile {
	doc, err := modeloffers.DecodeFiles(imageOffersJSON, imageOfferDetailsJSON)
	if err != nil {
		panic(fmt.Errorf("decode embedded PyTorch model offers: %w", err))
	}
	filesByModel := make(map[string][]VideoModelFile, len(doc.Offers))
	for _, offer := range doc.Offers {
		switch offer.Model {
		case fluxKleinModel, fluxKleinCompactModel, zImageModel:
		default:
			panic(fmt.Errorf("unexpected embedded PyTorch model offer %q", offer.Model))
		}
		if _, exists := filesByModel[offer.Model]; exists {
			panic(fmt.Errorf("repeated embedded PyTorch model offer %q", offer.Model))
		}
		if offer.Engine != "pytorch" || len(offer.Modalities) != 1 || offer.Modalities[0] != torchProfileImage ||
			offer.License == "" || offer.Terms != "" {
			panic(fmt.Errorf("invalid engine, modality or license for PyTorch model offer %q", offer.Model))
		}
		files := make([]VideoModelFile, 0, len(offer.Files))
		details := doc.Of(offer)
		for i, f := range offer.Files {
			file, err := imageOfferFile(offer.Model, offer.License, f, modeloffers.FilePath(details, i))
			if err != nil {
				panic(fmt.Errorf("PyTorch model offer %q: %w", offer.Model, err))
			}
			files = append(files, file)
		}
		if err := validFiles(offer.Model, files); err != nil {
			panic(err)
		}
		filesByModel[offer.Model] = files
	}
	return filesByModel
}

func torchImageFiles(model string) []VideoModelFile {
	files := imageOfferFiles[model]
	if len(files) == 0 {
		panic(fmt.Errorf("missing files for embedded PyTorch model offer %q", model))
	}
	return files
}

func imageOfferFile(model, license string, f registration.OfferFile, readPath string) (VideoModelFile, error) {
	if len(f.Sources) != 1 || f.Sources[0].Scheme != "https" || f.Sources[0].Credential != "" {
		return VideoModelFile{}, fmt.Errorf("file %q requires one HTTPS source without credentials", f.Name)
	}
	digest, ok := strings.CutPrefix(f.Artifact.Digest, "sha256:")
	if !ok {
		return VideoModelFile{}, fmt.Errorf("file %q requires a SHA-256 digest", f.Name)
	}

	// Setup still accepts a Hugging Face repository, revision and relative
	// path. Keep that split and leave the override empty when the local
	// preferred locator already matches the published path.
	const host = "https://huggingface.co/"
	locator := f.Sources[0].Locator
	repo, published, ok := strings.Cut(locator, "/resolve/")
	repoPath := strings.TrimPrefix(repo, host)
	revision, filePath, pinned := strings.Cut(published, "/")
	if !ok || repo == repoPath || strings.Count(repoPath, "/") != 1 ||
		strings.HasPrefix(repoPath, "/") || strings.HasSuffix(repoPath, "/") || path.Clean(repoPath) != repoPath ||
		!pinned || !lowerHex(revision, 40) || filePath == "" ||
		path.IsAbs(filePath) || path.Clean(filePath) != filePath || strings.HasPrefix(filePath, "../") || path.Base(filePath) != f.Name ||
		strings.ContainsAny(repoPath+filePath, "\\%?#:@\r\n\t ") {
		return VideoModelFile{}, fmt.Errorf("file %q requires a revision-pinned Hugging Face source", f.Name)
	}
	locators, blob := imageOfferLocators(model, f.Role, f.Name)
	if len(locators) == 0 {
		return VideoModelFile{}, fmt.Errorf("unknown role %q for file %q", f.Role, f.Name)
	}
	if readPath != locators[len(locators)-1] {
		return VideoModelFile{}, fmt.Errorf("file %q has path %q; the engine reads it at %q", f.Name, readPath, locators[len(locators)-1])
	}
	if filePath == locators[len(locators)-1] {
		filePath = ""
	}
	return VideoModelFile{
		Role: f.Role, Name: f.Name, Size: f.Artifact.Size, SHA256: digest, GitBlobSHA1: blob,
		Source: repo, Revision: revision, SourcePath: filePath, License: license, Locators: locators,
	}, nil
}

func imageOfferLocators(model, role, name string) ([]string, string) {
	if blob, ok := imageTokenizerGitBlobs[role]; ok {
		return []string{"flux2-klein-4b/tokenizer/" + name, "tokenizer/" + name}, blob
	}

	folder := "zimage"
	var category string
	switch role {
	case torchRoleFluxTransformer:
		folder, category = "flux2-klein", "diffusion_models"
	case torchRoleFluxVAE:
		folder, category = "flux2-klein", "vae"
	case torchRoleZImageTransformer:
		category = "diffusion_models"
	case torchRoleZImageVAE:
		category = "vae"
	case torchRoleQwen3:
		if model == fluxKleinCompactModel {
			folder = "flux2-klein"
		}
		category = "text_encoders"
	default:
		return nil, ""
	}
	return []string{folder + "/" + name, category + "/" + name, "split_files/" + category + "/" + name}, ""
}

// Flux2Klein4BTorch is Black Forest Labs' FLUX.2 [klein] 4B text to image on
// PyTorch for ROCm, using the start-image preset measured in
// research/live-runs/2026-10-02.md: 512x512 in four steps with
// guidance 1 (the distilled model needs no classifier-free guidance). Its
// weights are Comfy-Org's single files in OA's model folders, the
// transformer and VAE under Black Forest Labs' own tensor names and the
// Qwen3 4B text encoder under Hugging Face's; its tokenizer is BFL's.
// Every tensor the engine builds from them equals, byte for byte, a tensor
// of the files the live run loaded: the transformer through Diffusers'
// FLUX.2 key conversion, the VAE through flux2-vae-keys.json once rounded
// to BF16, and the text encoder by name except the MLP of its last layer,
// which the pipeline never reads (it takes layers 9, 18 and 27).
var Flux2Klein4BTorch = TorchModelSet{
	Name:    fluxKleinModel,
	Review:  torchReview,
	Profile: torchProfileImage,
	// Diffusers' Flux2KleinPipeline as the live run called it.
	Preset:     TorchPreset{Steps: 4, Guidance: 1, Width: 512, Height: 512},
	Sizes:      [][2]int{{512, 512}},
	FirstFrame: FirstFrameNone,
	// Phase 1 of 2026-10-02: 16.4 GiB allocated, 17.5 GiB reserved with
	// FLUX.2 loaded and the start image made. The live walkthrough of the
	// same day (research/live-runs/2026-10-02-walkthrough.md, scene 2, D9)
	// reserved 18,828,230,656 bytes (17.54 GiB) for one 512x512 image,
	// above a 17.5 GiB lease; the lease is that peak with about 5 percent
	// above it, as for Hummingbird-XT.
	Lease: gibTenths(185),
	// Phase 1: 19.0 GB peak process commit, with about 30 percent above it.
	Commit:    25 << 30,
	StepShare: map[string]int{"": 85},
	// Both sets in one process: phase 1 of
	// 2026-10-02 reserved 40.9 GiB with the BF16 decode (run E of
	// 2026-10-01: 40.5) and 44.4 GiB with the F32 decode; the process
	// committed 42.6 and 48.3 GB at those peaks.
	Beside: []TorchBeside{{Set: "hummingbird-xt-i2v", Option: "decode-dtype",
		Lease: map[string]int64{"bf16": gibTenths(409), "f32": gibTenths(444)}, Commit: 55 << 30}},
	Files: torchImageFiles(fluxKleinModel),
}

// Flux2Klein4BCompactTorch is FLUX.2 [klein] 4B from its compact files,
// 8.26 GB against the BF16 set's 16.13 GB: the FP8 transformer and the
// FP8/NVFP4 encoder the engine turns to BF16 at load, with the BF16 set's
// VAE and tokenizer. It runs the BF16 set's pipeline and preset; its lease,
// commit and figures beside Hummingbird-XT are the BF16 set's until a GPU
// run measures its own (the weights it holds are the same BF16 shapes).
var Flux2Klein4BCompactTorch = func() TorchModelSet {
	s := Flux2Klein4BTorch
	s.Name = fluxKleinCompactModel
	s.Beside = slices.Clone(Flux2Klein4BTorch.Beside)
	s.Files = torchImageFiles(s.Name)
	return s
}()

// Roles of a Z-Image set's own files, as the engine script names them in
// its load message; its text encoder and tokenizer are the FLUX.2 [klein]
// roles, since both read the same Qwen3 4B files.
const (
	torchRoleZImageTransformer = "zimage-transformer"
	torchRoleZImageVAE         = "zimage-vae"
)

// ZImageTurboTorch is Tongyi-MAI's Z-Image-Turbo text to image on PyTorch
// for ROCm, through Diffusers' ZImagePipeline: Comfy-Org's single files,
// the transformer through Diffusers' own Z-Image key conversion, the FLUX.1
// autoencoder through its LDM key conversion, and the Qwen3 4B encoder and
// tokenizer FLUX.2 [klein] reads, byte for byte the same files. The turbo
// model is distilled to nine steps without guidance (its model card).
var ZImageTurboTorch = TorchModelSet{
	Name:       zImageModel,
	Review:     torchReview,
	Profile:    torchProfileImage,
	Preset:     TorchPreset{Steps: 9, Guidance: 0, Width: 1024, Height: 1024},
	Sizes:      [][2]int{{1024, 1024}, {768, 768}, {512, 512}},
	FirstFrame: FirstFrameNone,
	// 2026-11-10 on the Radeon 8060S: 20.8 GB reserved once loaded and a
	// 31.7 GB (29.5 GiB) peak for one 1024x1024 image in 131 s, load
	// included, under a 34 GiB job limit; the lease is that peak with about
	// 5 percent above it, and the commit that limit with a margin.
	Lease:     gibTenths(310),
	Commit:    40 << 30,
	StepShare: map[string]int{"": 85},
	Timings:   []TorchTiming{{Width: 1024, Height: 1024, Seconds: 131, Family: TargetFamily()}},
	// Beside either FLUX.2 [klein] in one process: both sets' own figures
	// together, until a run measures them side by side.
	Beside: []TorchBeside{
		{Set: "flux2-klein-4b", Lease: map[string]int64{"": gibTenths(310 + 185)}, Commit: (40 + 25) << 30},
		{Set: "flux2-klein-4b-compact", Lease: map[string]int64{"": gibTenths(310 + 185)}, Commit: (40 + 25) << 30},
	},
	Files: torchImageFiles(zImageModel),
}

// beside is the measured lease and commit of s and other resident in one
// engine process, with other's options, read from either set's figures.
func (s TorchModelSet) beside(other TorchModelSet, otherOptions map[string]string, options map[string]string) (int64, uint64, bool) {
	for _, pair := range []struct {
		from, to TorchModelSet
		chosen   map[string]string
	}{{s, other, otherOptions}, {other, s, options}} {
		for _, b := range pair.from.Beside {
			if b.Set != pair.to.Name {
				continue
			}
			lease, ok := b.Lease[pair.to.option(pair.chosen, b.Option)]
			return lease, b.Commit, ok
		}
	}
	return 0, 0, false
}

// TorchCommitTogether is the per-process memory limit of an engine serving
// a, with a person's options, and b in one process: their measured commit
// together with its margin, or the larger of their own when they were never
// measured together (PYTORCH-T10).
func TorchCommitTogether(a TorchModelSet, options map[string]string, b TorchModelSet) uint64 {
	if _, commit, ok := a.beside(b, nil, options); ok {
		return commit
	}
	return max(a.Commit, b.Commit)
}

// bounds is what the set holds a caller to.
func (s TorchModelSet) bounds() videoBounds {
	return videoBounds{Width: s.Preset.Width, Height: s.Preset.Height, FPS: s.Preset.FPS, Sizes: s.Sizes,
		MaxFrames: s.MaxFrames, MaxFPS: s.MaxFPS, FirstFrame: s.FirstFrame}
}

// option is the chosen value of the named option in chosen, or its default.
func (s TorchModelSet) option(chosen map[string]string, name string) string {
	for _, o := range s.Options {
		if o.Name == name {
			if v, ok := chosen[name]; ok {
				return v
			}
			return o.Values[0]
		}
	}
	return ""
}

// checkOptions refuses an option the set does not offer or a value it does
// not allow.
func (s TorchModelSet) checkOptions(chosen map[string]string) error {
	for name, value := range chosen {
		i := slices.IndexFunc(s.Options, func(o TorchOption) bool { return o.Name == name })
		if i < 0 {
			return fmt.Errorf("the model set %s has no option %q", s.Name, name)
		}
		if !slices.Contains(s.Options[i].Values, value) {
			return fmt.Errorf("the model set %s's option %s is one of %s, not %q", s.Name, name, strings.Join(s.Options[i].Values, ", "), value)
		}
	}
	return nil
}

// ParseTorchOptions reads NAME=VALUE entries of --video-model-option and
// refuses an option set does not offer or a value it does not allow.
func ParseTorchOptions(set TorchModelSet, entries []string) (map[string]string, error) {
	out := map[string]string{}
	for _, e := range entries {
		name, value, ok := strings.Cut(e, "=")
		if !ok || name == "" || value == "" {
			return nil, fmt.Errorf("--video-model-option takes NAME=VALUE, not %q", e)
		}
		if _, seen := out[name]; seen {
			return nil, fmt.Errorf("--video-model-option names %s twice", name)
		}
		out[name] = value
	}
	return out, set.checkOptions(out)
}

// valid refuses a set that cannot be enforced as written.
func (s TorchModelSet) valid() error {
	// A video set runs AMD's reviewed source; an image set runs the venv's
	// reviewed packages alone.
	if s.Name == "" || len(s.Files) == 0 || s.Profile == torchProfileVideo && len(s.Source) == 0 {
		return errors.New("the PyTorch model set names no files or no source")
	}
	if s.Profile != torchProfileVideo && s.Profile != torchProfileImage {
		return fmt.Errorf("the PyTorch model set's profile %q is neither video nor image", s.Profile)
	}
	if err := validFiles(s.Name, s.Files); err != nil {
		return err
	}
	modules := map[string]bool{}
	for _, f := range s.Source {
		if f.Module == "" || modules[f.Module] || f.Path == "" || path.IsAbs(f.Path) || path.Clean(f.Path) != f.Path ||
			strings.HasPrefix(f.Path, "../") || strings.ContainsAny(f.Path, `\:`) || f.Size < 1 || !lowerHex(f.SHA256, 64) {
			return fmt.Errorf("the PyTorch model set's source file %q is not one pinned, clean relative path", f.Path)
		}
		modules[f.Module] = true
	}
	p := s.Preset
	switch {
	case p.Width < 32 || p.Height < 32 || p.Width%32 != 0 || p.Height%32 != 0:
		return errors.New("the PyTorch model set's preset size is not a multiple of 32")
	case !slices.Contains(s.Sizes, [2]int{p.Width, p.Height}):
		return errors.New("the PyTorch model set's preset size is not one of its sizes")
	case s.Lease < 1:
		return errors.New("the PyTorch model set has no measured lease")
	}
	if s.Profile == torchProfileImage {
		switch {
		case p.Steps < 1 || p.Steps > 50 || len(p.Timesteps) != 0:
			return errors.New("the PyTorch image set's preset is not 1 to 50 steps")
		case s.FirstFrame != FirstFrameNone || s.MaxFrames != 0 || s.MaxFPS != 0 || p.FPS != 0:
			return errors.New("the PyTorch image set names frames, a rate or a first frame")
		}
	} else {
		switch {
		case len(p.Timesteps) == 0 || len(p.Timesteps) > 50 || p.Steps != 0:
			return errors.New("the PyTorch model set's preset has no timesteps")
		case s.MaxFrames < 1 || sdcpp.AlignFrames(s.MaxFrames) != s.MaxFrames || s.MaxFrames > videoparams.MaxVideoFrames:
			return fmt.Errorf("the PyTorch model set's %d frames is not 4n+1 within the engine's bound", s.MaxFrames)
		case s.MaxFPS < 1 || s.MaxFPS > videoparams.MaxVideoFPS || p.FPS < 1 || p.FPS > s.MaxFPS:
			return fmt.Errorf("the PyTorch model set's rate %d is outside the engine's bound or below its preset", s.MaxFPS)
		}
	}
	for _, b := range s.Beside {
		// Figures beside a set with no options name no option and hold one
		// lease, keyed "".
		if b.Set == "" || b.Set == s.Name || len(b.Lease) == 0 || b.Commit == 0 || b.Option == "" && len(b.Lease) != 1 {
			return fmt.Errorf("the PyTorch model set's figures beside %q are incomplete", b.Set)
		}
		for value, lease := range b.Lease {
			if (value == "") != (b.Option == "") || lease <= s.Lease {
				return fmt.Errorf("the PyTorch model set's lease beside %s is not above its own", b.Set)
			}
		}
	}
	for _, size := range s.Sizes {
		if size[0] < 32 || size[1] < 32 || size[0]%32 != 0 || size[1]%32 != 0 || size[0] > 1280 || size[1] > 1280 {
			return fmt.Errorf("the PyTorch model set's size %dx%d is not a multiple of 32 within 1280", size[0], size[1])
		}
	}
	switch s.FirstFrame {
	case FirstFrameOptional, FirstFrameRequired, FirstFrameNone:
	default:
		return fmt.Errorf("the PyTorch model set's first frame %q is none of optional, required and none", s.FirstFrame)
	}
	for _, o := range s.Options {
		if o.Name == "" || len(o.Values) == 0 {
			return fmt.Errorf("the PyTorch model set's option %q has no values", o.Name)
		}
	}
	return nil
}

// File is the file of the set passed with role.
func (s TorchModelSet) File(role string) (VideoModelFile, bool) {
	for _, f := range s.Files {
		if f.Role == role {
			return f, true
		}
	}
	return VideoModelFile{}, false
}

// TorchModelPlaces is the record of where each pinned file of a PyTorch set
// was found, and TorchModelRecord the metadata record of their placed proof,
// both in the provider's private state and apart from an sd-server set of
// the same name.
func TorchModelPlaces(stateDir string, set TorchModelSet) string {
	return filepath.Join(stateDir, "models-torch-"+set.Name+".places")
}

// TorchModelRecord is the metadata record of a PyTorch set's placed files.
func TorchModelRecord(stateDir string, set TorchModelSet) string {
	return filepath.Join(stateDir, "models-torch-"+set.Name+".files")
}
