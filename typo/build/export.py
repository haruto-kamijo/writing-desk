import sys, torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
src, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
m = AutoModelForTokenClassification.from_pretrained(src, local_files_only=True, attn_implementation="eager").eval()
enc = tok("今日は天気がいいので散歩に行きました。", return_tensors="pt")
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
torch.onnx.export(W(m), (enc["input_ids"], enc["attention_mask"]), out, input_names=["input_ids","attention_mask"], output_names=["logits"],
  dynamic_axes={"input_ids":{0:"b",1:"t"},"attention_mask":{0:"b",1:"t"},"logits":{0:"b",1:"t"}}, opset_version=18, dynamo=False)
print("ok", out)
