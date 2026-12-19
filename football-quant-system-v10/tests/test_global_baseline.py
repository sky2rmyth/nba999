from app.train_global_baseline import probabilities, wilson

def test_poisson_probabilities_are_valid_and_complementary():
    p, over=probabilities(1.4,1.1)
    assert len(p)==3
    assert abs(sum(p)-1)<1e-9
    assert 0<=over<=1

def test_wilson_interval_contains_observed_rate():
    lo,hi=wilson(60,100)
    assert lo<0.60<hi
