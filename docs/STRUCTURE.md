# Depo yapısı ve yol eşlemesi

Yeniden düzenleme dosya konumu, modül içe aktarmaları ve yol sabitlerini
değiştirir; deney ayarlarını, algoritma davranışını veya raporlanan sonuçları
değiştirmez. İzlenen VJM ham dosyaları yalnızca `git mv` ile taşınmıştır.

## Kod ve testler

| Eski yol | Yeni yol |
|---|---|
| `configs/experiment.yaml` | `configs/main.yaml` |
| `scripts/make_figures.py` | `gpfc/analysis/figures.py` |
| `shm_gp/analysis.py` | `gpfc/analysis/statistics.py` |
| `shm_gp/common_jensen.py` | `gpfc/analysis/jensen_common.py` |
| `shm_gp/independent_jensen.py` | `gpfc/analysis/jensen_independent.py` |
| `shm_gp/jensen_analysis.py` | `gpfc/analysis/jensen_posthoc.py` |
| `shm_gp/data.py` | `gpfc/core/data.py` |
| `shm_gp/engine.py` | `gpfc/core/evolution.py` |
| `shm_gp/ridge.py` | `gpfc/core/ridge.py` |
| `shm_gp/semantic.py` | `gpfc/core/selection.py` |
| `shm_gp/trees.py` | `gpfc/core/trees.py` |
| `shm_gp/benchmark.py` | `gpfc/experiment/run_single.py` |
| `shm_gp/pilot.py` | `gpfc/experiment/pilot.py` |
| `shm_gp/runner.py` | `gpfc/experiment/run_all.py` |
| `shm_gp/scheduler.py` | `gpfc/experiment/scheduler.py` |
| `shm_gp/methods.py` | `gpfc/methods/size_control.py` |
| `shm_gp/vicinal.py` | `gpfc/methods/vicinal.py` |
| `shm_gp/vjm.py` | `gpfc/methods/vjm.py` |
| `tests/test_data.py` | `tests/core/test_data.py` |
| `tests/test_ridge.py` | `tests/core/test_ridge.py` |
| `tests/test_semantic.py` | `tests/core/test_selection.py` |
| `tests/test_trees.py` | `tests/core/test_trees.py` |
| `tests/test_benchmark.py` | `tests/experiment/test_run_single.py` |
| `tests/test_protocol_config.py` | `tests/experiment/test_config.py` |
| `tests/test_runner_analysis.py` | `tests/experiment/test_runner_analysis.py` |
| `tests/test_scheduler.py` | `tests/experiment/test_scheduler.py` |
| `tests/test_figures.py` | `tests/analysis/test_figures.py` |
| `tests/test_independent_jensen.py` | `tests/analysis/test_jensen_independent.py` |
| `tests/test_jensen_analysis.py` | `tests/analysis/test_jensen_posthoc.py` |
| `tests/test_methods.py` | `tests/methods/test_size_control.py` |
| `tests/test_vjm.py` | `tests/methods/test_vjm.py` |

## Sonradan kaldırılan terminal yardımcıları

| Dosya | Önceki işlev | Kaldırılma gerekçesi |
|---|---|---|
| `scripts/monitor_size_control.ps1` | İlk deneyin yerel günlük ve koşu durumunu terminalde izlemek | Yalnızca gözlem kolaylığı sağlıyordu; deney kodu ve sonuç üretimi buna bağlı değil. |
| `scripts/monitor_vjm_comparison.ps1` | VJM karşılaştırmasının günlük ve koşu durumunu terminalde izlemek | Yalnızca gözlem kolaylığı sağlıyordu; deney kodu ve sonuç üretimi buna bağlı değil. |
| `scripts/run.sh` | Deney ve analiz modüllerini arka planda başlatmak | Aynı Python modülleri README'deki komutlarla doğrudan çalıştırılabiliyor; bilimsel işlev eklemiyordu. |

Bu dosyalar boş değildi; terminal üzerinden çalıştırma ve gözlemleme için
yardımcı betiklerdi. Kaldırılmaları algoritmayı, deney ayarlarını, ham veriyi
veya raporlanan sonuçları değiştirmez.

## Sonuçlar

| Eski yol | Yeni yol |
|---|---|
| `REPORT.md` | `results/size_control/REPORT.md` |
| `results/tables/` | `results/size_control/tables/` |
| `results/figures/` | `results/size_control/figures/` |
| `results/jensen/` | `results/jensen_posthoc/` |
| `results/raw/.gitkeep` | `results/size_control/raw/.gitkeep` |
| `results/logs/.gitkeep` | `results/size_control/logs/.gitkeep` |
| `results/tables/.gitkeep` | `results/size_control/tables/.gitkeep` |
| `results/figures/.gitkeep` | `results/size_control/figures/.gitkeep` |
| `results_v2/raw/` | `results/vjm_comparison/raw/` |
| `results_v2/raw/runs.csv` | `results/vjm_comparison/raw/runs.csv` |
| `results_v2/logs/` | `results/vjm_comparison/logs/` |
| `results_v2/logs/experiment_v2.log` | `results/vjm_comparison/logs/experiment.log` |
| `results_v2/logs/experiment_v2.pid` | `results/vjm_comparison/logs/experiment.pid` |
| `results_v2/tables/` | `results/vjm_comparison/original_tables/` |
| `results_v2/REPORT_V2.md` | `results/vjm_comparison/original_tables/REPORT.md` |
| `results_v2_1/tables/` | `results/vjm_comparison/tables/` |
| `results_v2_1/raw/runs.csv` | `results/vjm_comparison/tables/run_level_metrics.csv` |
| `results_v2_1/figures/` | `results/vjm_comparison/figures/` |
| `results_v2_1/REPORT.md` | `results/vjm_comparison/REPORT.md` |

İlk deneyin `.gitignore` kapsamındaki yerel `results/raw/` ve `results/logs/`
dosyaları taşınmamıştır. İzlenen işaretçiler yeni konumlarına taşınırken bu
yerel dosyalar özgün yollarında bırakılmıştır; bu dosyalar temiz klonda
bulunmaz. VJM ham verileri izlenir ve yeni konumlarına baytları değiştirilmeden
taşınmıştır.

`gpfc/experiment/run_single.py` ve `gpfc/experiment/run_all.py` içindeki koşu
parmak izi kaynak listeleri yeni dosya yollarını kullanır. Yeniden adlandırma
eski koşuların yeni kodla parmak izi doğrulamasını geçersiz kılar; doğrulama
gevşetilmemiştir. Önceki kod ve düzen `v2.1-original-layout` etiketiyle
korunur.
