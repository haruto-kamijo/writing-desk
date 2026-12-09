# 誤字検出モデルを作り直す

`typo/model/` のモデルは、[sbintuitions/ja-typo-detector-modernbert-ja-base-70m](https://huggingface.co/sbintuitions/ja-typo-detector-modernbert-ja-base-70m)（MIT）を ONNX にして int8 に縮め、15MB ずつに分けたものです。

```sh
pip install torch transformers onnx onnxruntime onnxscript
huggingface-cli download sbintuitions/ja-typo-detector-modernbert-ja-base-70m --local-dir ja-typo-70m
python export.py ja-typo-70m m70m.onnx
python quant.py 70m          # m70m.onnx → m70m.q8.onnx
split -b 14500000 -d -a 1 m70m.q8.onnx ../model/model.q8.part
for f in ../model/model.q8.part?; do mv "$f" "$f.wasm"; done
cp ja-typo-70m/tokenizer.json ja-typo-70m/tokenizer_config.json ../model/
```

- Claude の Artifact は `.bin` を配れないので、分けたファイルは `.wasm` の名前にしています（中身はただのバイト列で、`typo.js` がつないで読みます）
- `tokenizer_config.json` の `tokenizer_class` は `PreTrainedTokenizer` に書き換えてあります（transformers.js で読むため）
- `tokenizer.json` の中の U+FFFD は、Artifact に上げるために `�` の形にしてあります
