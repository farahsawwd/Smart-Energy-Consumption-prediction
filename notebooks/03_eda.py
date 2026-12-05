"""Run from the repository root: python -m notebooks.03_eda
Prints the EDA numbers and saves all charts to reports/figures/."""
import logging
from pathlib import Path
import pandas as pd
from energyiq import analysis as an, visualization as viz

BASE = Path(__file__).resolve().parents[1]
FIG = BASE / 'report/figures'

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BASE / 'data/cleaned_energy_data.csv', parse_dates=['date'])

    print('SUMMARY', an.data_summary(df), sep='\n')
    print('\nDESCRIPTIVE STATS', an.descriptive_stats(df), sep='\n')
    print('\nHOURLY', an.hourly_profile(df), sep='\n')
    print('\nDAILY', an.daily_profile(df), sep='\n')
    print('\nMONTHLY', an.monthly_profile(df), sep='\n')
    peaks = an.peak_periods(df)
    print(f"\nPEAKS: threshold={peaks['threshold']:.0f} Wh, rows={peaks['peak_rows']}, top hour={peaks['top_hour']}")
    print(peaks['top_readings'].to_string(index=False))
    print('\nCORRELATIONS', an.correlations(df), sep='\n')

    charts = {'time_series': viz.plot_time_series, 'distribution': viz.plot_distribution,
              'hourly': viz.plot_hourly, 'daily': viz.plot_daily, 'monthly': viz.plot_monthly,
              'weekday_weekend': viz.plot_weekday_weekend, 'heatmap': viz.plot_heatmap,
              'peaks': viz.plot_peaks, 'correlations': viz.plot_correlations}
    for name, fn in charts.items():
        fn(df).savefig(FIG / f'{name}.png', dpi=130)
    print(f'\nSaved {len(charts)} charts to {FIG}')
