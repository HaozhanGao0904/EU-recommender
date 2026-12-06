"""Cancel Modal function calls by id: python modalcancel.py <call id> [...]."""
import sys, modal
for cid in sys.argv[1:]:
    modal.FunctionCall.from_id(cid).cancel()
    print("cancelled", cid)
