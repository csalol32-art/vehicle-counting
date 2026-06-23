import json
import pandas as pd
from datetime import datetime


def save_results(results, json_path):
    """Сохранение результатов в JSON"""
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': results
        }, f, indent=2, ensure_ascii=False)


def generate_report(df_results, output_path):
    """Генерация отчёта в Excel"""
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Основная таблица
        df_results.to_excel(writer, sheet_name='Comparison', index=False)
        
        # Статистика
        stats = df_results.describe()
        stats.to_excel(writer, sheet_name='Statistics')