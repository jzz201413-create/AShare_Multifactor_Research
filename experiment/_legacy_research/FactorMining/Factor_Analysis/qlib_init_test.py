import os
import sys
import traceback
import inspect

os.environ["JOBLIB_TEMP_FOLDER"] = r"C:\qlib_tmp"
os.environ["TEMP"] = r"C:\qlib_tmp"
os.environ["TMP"] = r"C:\qlib_tmp"

os.makedirs(r"C:\qlib_tmp", exist_ok=True)

print("Python:", sys.executable, flush=True)
print("Provider:", r"C:\Users\却下水晶帘\Desktop\AKShare_Quant\Data\Qlib\pipeline\qfq\e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98", flush=True)

try:
    import qlib
    from qlib.constant import REG_CN
    from qlib.config import C

    print("Qlib version:", getattr(qlib, "__version__", "unknown"), flush=True)
    print("qlib.init signature:", inspect.signature(qlib.init), flush=True)
    print("Before init, kernels:", C.kernels, flush=True)

    qlib.init(
        provider_uri=r"C:\Users\却下水晶帘\Desktop\AKShare_Quant\Data\Qlib\pipeline\qfq\e4c25c78959e9c45583d0e1a5216f987138e5f77e4db2d39b209181a15c70e98",
        region=REG_CN,
        kernels=1
    )

    print("QLIB_INIT_SUCCESS", flush=True)
    print("After init, kernels:", C.kernels, flush=True)

except BaseException:
    traceback.print_exc()
    sys.exit(1)
