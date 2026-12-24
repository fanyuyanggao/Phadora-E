# Phadora-E

Phadora-E predicts the single-crystal elastic constants C11, C12 and C44 of BCC and FCC solid solutions
and the average dislocation contrast factor C0 (h00) used in X-ray line profile analysis. The model is
trained on first-principles data for alloys with one to four elements and is designed for high-entropy
alloys with five or more.

![Phadora-E](docs/gui_predict.png)

## Installation

**Windows:** download `Phadora-E-…-windows-x64.zip` from the [releases](../../releases), unpack it and run
`Phadora-E.exe`.

**From source** (Python 3.10 or newer):

```
git clone https://github.com/fanyuyanggao/Phadora-E.git
cd Phadora-E
pip install -r requirements.txt
python main.py
```

On Windows, `install.bat` and `start.bat` do the same.

**Model:** press *Download model* in the program or run `python main.py download`. The trained model is
hosted on [Hugging Face](https://huggingface.co/FanyuyangGao/Phadora-E).

## Usage

### Graphical interface

* **Predict:** enter one alloy per line or import a table, press *Predict*, and export the results to Excel
  or CSV.
* **Train:** choose a training table and an output folder and press *Start training*. A stopped run
  continues when it is started again with the same data and folder.

### Command line

```
python main.py predict  --composition CoCrFeMnNi --phase FCC
python main.py predict  --input examples/alloys.csv --output results.xlsx
python main.py train    --data training.csv --out runs/my_model
python main.py predict  --model runs/my_model/model --composition CoCrFeMnNi --phase FCC
python main.py evaluate --input reference.csv --output report
```

`python main.py --help` lists all commands.

### Python

```python
from phadora_e import Predictor

model = Predictor("models/Phadora-E")
r = model.predict_one("CoCrFeMnNi", "FCC")
print(r["C11"], r["C12"], r["C44"])          # GPa
print(r["C0"], r["C0_low"], r["C0_high"])    # midpoint and edge-to-screw range
```

## Input

Compositions are given in atomic amounts, for example `CoCrFeMnNi`, `Al0.3CoCrFeNi`, `Cu 70 Zn 30` or
`Nb:0.4 Ti:0.4 Zr:0.2`, with up to nine elements. Tables can be `.csv`, `.xlsx` or `.json` files.

| Column | Prediction | Training | Meaning |
|---|---|---|---|
| `phase` | required | required | `BCC` or `FCC` |
| `composition` | required | required | atomic amounts |
| `C11_GPa`, `C12_GPa`, `C44_GPa` | | required | elastic constants |
| `record_id` | optional | optional | unique name |
| `method_group` | optional | optional | `CPA` (default), `PAW` or `OTHER` |
| `temperature_K`, `pressure_GPa` | optional | optional | 298.15 K and ambient pressure if empty |
| `source` | | recommended | publication or data set |
| `magnetism` | | optional | magnetic state |

Training needs pure elements and at least three compositions of every alloy order for each phase. See
`examples/` for sample files.

## Output

| Column | Meaning |
|---|---|
| `C11_GPa`, `C12_GPa`, `C44_GPa` | elastic constants |
| `B_GPa`, `Cprime_GPa`, `A_Zener` | bulk modulus, C′ = (C11 − C12)/2, anisotropy C44/C′ |
| `C0` | midpoint of the pure-edge and pure-screw contrast factors |
| `C0_low`, `C0_high` | range between pure edge and pure screw |
| `weight_L1` … `weight_L4` | weights of the model levels |
| `notes` | remarks on the prediction |

Slip systems: {110}⟨111⟩ for BCC and {111}⟨110⟩ for FCC. C′ and C44 have a lower limit of 1 GPa.

## Method

| Level | Training alloys | Model |
|---|---|---|
| L1 | pure elements | composition average |
| L2, L3, L4 | up to 2, 3, 4 elements | subset-lattice encoders and a Deep Forest |

A gate combines the levels with weights fitted on out-of-fold predictions. C0 is calculated from the
elastic constants with [DISCO](https://github.com/PaoloScardi/DISCO).

## Tests

```
pip install pytest
python -m pytest tests
```

## Licence

GPL-3.0. Third-party components are listed in `THIRD_PARTY_NOTICES.txt`.
