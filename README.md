# Sine sampling simulator

A sine wave is sampled, then rebuilt with the Shannon sinc series. Change the sampling rate and the blue curve is redrawn from the formulas below.

The black curve is the original wave, the red dots are the samples, and the blue curve is what the samples determine.

```text
x(t) = cos(2π f t + φ)
x[n] = x(n / fs)
```

When `fs = 2f` and a sample sits at time 0, the samples collapse to one number:

```text
x[n] = (−1)^n cos φ
s(t) = cos φ · cos(2π f t)
```

`s(t)` passes through every dot. It equals the original wave only when the dots land on the crests. When `fs > 2f`, the infinite sinc series equals the original wave. A sum that only sees a few cycles is still short of that, especially at a rate such as `2.01f`.

## Open it in a browser

https://emregulbay.github.io/sine-sampling-simulator/

## Run the Python window

```text
pip install -r requirements.txt
python simulator.py
```

The sampling rate is the field labeled `fs/f`. Press the example buttons to compare `fs = 2f`, a short sum at `fs = 2.01f`, a long sum at the same rate, and `fs = 4f`.

`sampling.py` holds the formulas. `python sampling.py` checks the two cases: at two samples per cycle the series misses the crests, and just above that rate a long sum follows the original wave.
