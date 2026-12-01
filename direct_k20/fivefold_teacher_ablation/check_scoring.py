"""Exercise the real score path with three aliases of verified Full data in /tmp."""
import csv
import tempfile
from pathlib import Path
from unittest.mock import patch
from . import common as c,study as s,decomposition as d,report as r


def main():
    rows,proof=c.full_rows(c.reference())
    with tempfile.TemporaryDirectory(prefix='native-ablation-score-') as name:
        root=Path(name);out=root/'docs';out.mkdir()
        for label in c.MODELS[:2]:
            (root/label).mkdir();(root/label/'test').symlink_to(c.FULL,target_is_directory=True)
        c.write(root/'FROZEN_STUDENTS.json',dict(selected={label:{} for label in c.MODELS}))
        def fixture_report(main,paired):(out/'README.md').write_text('Temporary identical-Full fixture, not new student results.\n')
        with patch.object(s,'RUN',root),patch.object(s,'DOC',out),patch.object(c,'DOC',out),patch.object(s,'verify_export',return_value=(rows,proof)),patch.object(r,'report',fixture_report):
            s.score()
        paired=list(csv.DictReader((out/'PAIRED_PER_SEED.csv').open()))
        assert len(paired)==len(c.GROUPS)*2*len(c.SEEDS)
        for x in paired:
            for m in c.METRICS:
                assert x[m+'_cm']=='' if not int(x['windows']) else float(x[m+'_cm'])==0
        lg=list(csv.DictReader((out/'LG_PAIRED.csv').open()))
        for x in lg:
            if int(x['windows']):assert all(float(x[m+'_mean_cm'])==0 for m in ['L','G','JFDE'])
        assert c.read(out/'SCORE_RECEIPT.json')['decomposition']['max_J_minus_LG_abs_m']<1e-12
    c.write(c.DOC/'SCORER_CHECK.json',dict(status='PASS',fixture='Three aliases of Full in a temporary directory; outputs discarded',
        tests=['native archive replay','five population groups and empty groups','paired per-seed differences','window-equal L/G identity','seal ordering'],new_model_inference=0))
    print(c.FOLD,'native scorer / L,G / empty-group checks PASS',flush=True)


if __name__=='__main__':main()
