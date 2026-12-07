# Demo model

`model.onnx` is the trained model behind the live demo at
<https://saravanan-a-r.github.io/useless-dog/>. It is committed here so the
GitHub Pages site can be published without training anything in CI.

It is the same file that is published on Hugging Face as
[saravanan-arjuna-ravi/useless-dog-178K-onnx](https://huggingface.co/saravanan-arjuna-ravi/useless-dog-178K-onnx)
(100 epochs, best checkpoint at epoch 89, validation loss 0.0056).

To publish a retrained model, copy the exported file here and upload the same
file to Hugging Face, so the demo and the published model stay identical:

```bash
make data && make train && make export
cp hf_export/model.onnx demo/model.onnx
```

The tokenizer and preprocessor files the page needs are not duplicated: the
Pages workflow copies them from `tokenizer/` and `preprocessor/`, so they always
match the code. If you retrain with a different vocabulary, replace this file in
the same change.

Before publishing, `.github/workflows/pages.yml` runs `python demo/check_model.py`,
which loads this file with ONNX Runtime and checks that a few obvious commands
("make the dog happy", "look sad", ...) still move the dog the right way.
