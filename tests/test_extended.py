import numpy as np
import pandas as pd
from src.extended_analysis import grouped_indices,overlap
from src.visual_compare import ranked,answer_key,attribution_figure

def test_grouped_split_has_no_shared_patterns():
    g=np.repeat(np.arange(100),3)
    x=pd.DataFrame({"x":g})
    indices=grouped_indices(x,g)
    assert not any(overlap(g,indices).values())
    assert sum(map(len,indices))==len(g)

def test_equivalent_encoding():
    p=pd.DataFrame({"label":["a","b","c"],"shap":[-.7,.9,.1]})
    b=attribution_figure(p,"Signed bars")
    l=attribution_figure(p,"Lollipop")
    assert list(b.data[0].x)==list(l.data[-1].x)
    assert list(b.data[0].y)==list(l.data[-1].y)
    assert tuple(b.layout.xaxis.range)==tuple(l.layout.xaxis.range)
    assert answer_key(p)==("b","a")
