# RAM++ compatibility with Transformers 5

The upstream RAM++ BERT implementation uses helper functions and tokenizer attributes that changed in Transformers 5. Run these commands from the AtlasFunGraph repository root with its Python environment active. They download the matching source revision, apply the compatibility patch and install the patched package. [Compatibility patch](transformers-5.patch) · [Recognize Anything source ZIP](https://github.com/xinyu1205/recognize-anything/archive/7cb804a8609e9f4b1a50b7f31436d2df40bb9481.zip)

```bash
rampp_dir=$(mktemp -d)
rampp_revision=7cb804a8609e9f4b1a50b7f31436d2df40bb9481
curl -fL "https://codeload.github.com/xinyu1205/recognize-anything/zip/$rampp_revision" \
  -o "$rampp_dir/source.zip"
python -m zipfile -e "$rampp_dir/source.zip" "$rampp_dir"
rampp_source="$rampp_dir/recognize-anything-$rampp_revision"
patch -d "$rampp_source" -p1 < compat/rampp/transformers-5.patch
python -m pip install --no-deps "$rampp_source"
```

The patch carries forward the compatibility changes used by the original AtlasFunGraph environment. It affects legacy BERT helper imports, tokenizer loading and loading checkpoint label embeddings. The upstream license and notices accompany the patch. [License](LICENSE) · [Notices](NOTICE.txt) · [Checkpoint and tokenizer downloads](../../README.md#ram)
