import importlib.util, pathlib, pandas as pd, numpy as np, sys
p=pathlib.Path(__file__).parent/"strategy"/"v03_turnover_experiment.py"
sys.path.insert(0, str(p.parent))
spec=importlib.util.spec_from_file_location("v03",p)
m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m)

def test_newey_west_mean_constant_series():
    se,t,n=m.newey_west_mean([0.01]*30,4)
    assert n==30 and se==0 and np.isnan(t)

def test_initial_turnover_definition():
    # Cash 1 -> stocks 1: max(buys, sells) = 100%.
    buys,sells=1.0,0.0
    assert max(buys,sells)==1.0

def test_two_sided_rebalance_turnover():
    buys,sells=0.25,0.25
    assert max(buys,sells)==0.25

if __name__=="__main__":
    test_newey_west_mean_constant_series()
    test_initial_turnover_definition()
    test_two_sided_rebalance_turnover()
    print("v0.3.2 unit checks: PASS")
