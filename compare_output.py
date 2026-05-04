import pandas as pd

onnx = pd.read_csv("onnx_predictions.csv")
rfc  = pd.read_csv("rfc_predictions.csv")

# Align on ImageId in case row order differs
merged = onnx.merge(rfc, on="ImageId", suffixes=("_onnx", "_rfc"))

total     = len(merged)
matches   = (merged["Label_onnx"] == merged["Label_rfc"]).sum()
mismatches = total - matches

print(f"Total rows:   {total}")
print(f"Matching:     {matches}  ({matches/total*100:.2f}%)")
print(f"Mismatching:  {mismatches}  ({mismatches/total*100:.2f}%)")

#if mismatches > 0:
#    diff = merged[merged["Label_onnx"] != merged["Label_rfc"]]
#    print("\nMismatched rows:")
#    print(diff.to_string(index=False))