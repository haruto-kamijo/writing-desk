# 執筆机（writing-desk）

1人アドベントカレンダー（Qiita・Zenn・noteに毎日1本ずつ、25日で75本）を書くために作った、自分用のブログ執筆ツールです。本文は自分で書き、AIには材料を並べることと、軽く直すことだけを任せます。

紹介記事：https://qiita.com/haruto-kamijo/items/150f9d02e4d38ce6c48d

![通して読む画面](images/desk-read.png)

## できること

- **項目ごとに書く（Qiita・Zenn）**：見出しごとに、入れる内容（材料①②③）を見ながら自分の言葉で書き、確定していく
- **通して読む**：記事全体を上から並べ、その場で確定した文を直す。AIの手直し案は、今の文から変わった文に色を付けて見せる
- **書きなぐり（note）**：順番も見出しも気にせず1枚に書く
- **誤字の確かめ**：誤字かもしれない場所と種類を出す（直した文は作らない）。モデルはブラウザの中で動き、文を外に送らない
- **感想メモ**：始める前の予想・意外だったこと・大変だったことなどを書いておく欄。AIは感想メモに無い感想を作らない
- **操作の記録**：書く・確定する・直すといった操作を残し、あとで書き方を見直せる

![誤字の確かめ](images/desk-typo.png)

## 動かし方

### 手元で試す

```sh
python3 -m http.server 8000
# http://localhost:8000/ を開き、「JSON を読み込む」で examples/sample-qiita.json を読み込む
```

- 保存はブラウザの中（localStorage）になります
- AIの手直しは使えません（確定は自分の文だけでできます）。誤字の確かめは使えます
- `index.html` を直接開くと、誤字の確かめのファイルを読み込めないので、上のようにサーバーを立ててください

### Claude の Artifact として使う（作者の使い方）

`index.html` を Artifact として公開し、`typo/` 以下も一緒に置くと、次が使えるようになります。

- 共有データ（`db`）：記事を `articles/<記事のid>` に保存する。Claude Code から材料を入れ、書き終えた本文を読む
- ページの中のAI（`sample`）：軽い手直し、事実の部分の下書き、全体のつながりの確かめ
- コメント（`comments`）：画面から Claude Code に頼みごとを送る

Claude に頼る部分は、保存（Store）とAIの手直し（Editor）の2つだけに分けてあり、Claude の外では自動で localStorage と「AIなし」に切り替わります。

## 記事のデータ

1記事＝1つのJSONです（`examples/sample-qiita.json`）。

```
{ id, date, media: "qiita" | "zenn" | "note", title, structureConfirmed,
  mode?: "freewrite", freeText?,
  sections: [{ id, heading, intent, materials: [...], note, draft, proposal, final, state }] }
```

## 誤字の確かめについて

- モデル：[sbintuitions/ja-typo-detector-modernbert-ja-base-70m](https://huggingface.co/sbintuitions/ja-typo-detector-modernbert-ja-base-70m)（MIT）を ONNX にして int8 に縮めたもの（約71MB）。作り方は `typo/build/README.md`
- 実行：[onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.20.1（MIT、`typo/lib/`）。トークナイザーは [transformers.js](https://github.com/huggingface/transformers.js) 3.2.4 を CDN から読み込みます
- 日本語と英数字の間の空白は、モデルでは拾えないので規則で確かめています（作者の表記の決まり）
- 見逃すこともあります。直すかどうかは自分で決めてください

## ライセンス

MIT（`LICENSE`）。`typo/lib/` と `typo/model/` は、それぞれのライセンスに従います。
