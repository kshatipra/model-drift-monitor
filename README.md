# Model drift monitor

A machine learning model can get worse without any error message, simply because the new data no longer looks like the data it was trained on. This is called drift. Whether the predictions were right is often known only weeks later, so this project looks at the incoming data itself.

Needs Python 3.12 or newer.

```
pip install -r requirements.txt
python simulate.py
```

It simulates ten weeks. The model says from cell measurements whether a tumour is benign or malignant. From week 6 on, the measuring device reads the radius 15 % too large.

```
week  verdict  biggest change          PSI   accuracy (known only later)
   1  ok       mean radius            0.08   90.5%
   2  warning  mean smoothness        0.13   92.5%
   3  warning  mean texture           0.11   90.5%
   4  warning  mean smoothness        0.11   95.5%
   5  warning  mean smoothness        0.10   91.5%
   6  ALARM    mean radius            0.41   84.0%
   7  ALARM    mean radius            0.58   84.5%
   8  ALARM    mean radius            0.52   85.5%
   9  ALARM    mean radius            0.41   86.0%
  10  ALARM    mean radius            0.67   84.0%
```

The alarm comes in the first bad week and names the right measurement, without knowing a single correct answer.

## How it works

The values of the training data are cut into five bins with equally many values. Then the script counts how the new data spreads over the same bins. The PSI (population stability index) turns the difference into one number: 0 means no difference. Above 0.1 gives a warning and above 0.25 an alarm. These limits are common rules of thumb, not laws.

`drift.py` has this calculation, `simulate.py` the model and the ten weeks. Tests: `pytest`

## How reliable is it?

The simulation was repeated 200 times with different random numbers. The alarm was right every time: always in the bad weeks, never in the good ones. The warning is not much use here. It came up in 45 % of the good weeks, because with only 200 patients a week the numbers jump around that much by chance.

## Limits

- The data is the breast cancer set from scikit-learn, a real but small one with 569 patients. The weeks are drawn from the half that the model hasn't seen, so the same patient can appear more than once. The fault is made up.
- PSI looks at one measurement at a time. If each one looks normal but the combination is new, it notices nothing.
- This is a learning project and not for medical use.
