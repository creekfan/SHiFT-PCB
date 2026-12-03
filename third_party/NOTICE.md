# Third-party components

The frozen visual encoder and processor in the weight archive come from Qwen3-VL-4B-Instruct by the Qwen team. SHiFT-PCB extracts the visual tensors into a single shard and uses a corresponding visual-only index. The upstream model card identifies the license as Apache 2.0. [Model card](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) · [License text](Apache-2.0.txt)

SHiFT-PCB uses fixed positive and negative prompt embeddings derived from the OpenAI CLIP ViT-B/16 text encoder. The inference package stores those embeddings in the trained heads. [OpenAI CLIP](https://github.com/openai/CLIP)

The demo retrieves three images from the official DeepPCB repository. The authors specify research use for the dataset. Image names, revision and SHA-256 digests are listed in the sample loader. [DeepPCB](https://github.com/tangsanli5201/DeepPCB/tree/08e98c4db5922613fb97176eb3d6497d48260cb1) · [Sample loader](../examples/sample_inputs.py)
