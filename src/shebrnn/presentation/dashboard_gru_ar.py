"""Qt/Matplotlib comparison dashboard for GRU vs AR test reports."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


DEFAULT_REPORT = Path(
    "experiments/runs/gru_10ms_512_sin_normalizar/test_epoca5_vs_antigua_epoca7.json"
)
MODELS = (
    ("new", "GRU nueva, época {new_epoch}", "#7256c4"),
    ("baseline", "GRU antigua, época {baseline_epoch}", "#2c83c5"),
    ("ar_original", "AR normal", "#15917a"),
    ("ar_custom", "AR modificado", "#e6812e"),
)


def load_report(path):
    report = json.loads(Path(path).read_text())
    if report["split"] != "test" or not report["pooled_by_density"] or not report["results"]:
        raise ValueError("El informe debe contener resultados de test por perdida y semilla.")
    for row in report["pooled_by_density"]:
        if any(f"common_{name}_rmse_px" not in row for name, _, _ in MODELS):
            raise ValueError("El informe no contiene los cuatro modelos en el subconjunto comun.")
    return report


def make_figure(report):
    rows = report["pooled_by_density"]
    fig = Figure(figsize=(16, 9.5), facecolor="#f4f6fb", layout="constrained")
    grids = fig.add_gridspec(2, 2, height_ratios=(1.2, 1))
    for axis, coord in enumerate("XY"):
        ax = fig.add_subplot(grids[0, axis])
        positions = np.arange(len(rows))
        width = 0.19
        for i, (name, label, color) in enumerate(MODELS):
            values = [r[f"common_{name}_rmse_px"][axis] for r in rows]
            bars = ax.bar(
                positions + (i - 1.5) * width,
                values,
                width,
                color=color,
                label=label.format(**report),
            )
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        ax.set_xticks(positions, [f"{r['drop'] * 100:g}%" for r in rows])
        ax.set_xlabel("Pérdida solicitada")
        ax.set_ylabel("RMSE (px)")
        ax.set_title(f"Eje {coord} · subconjunto común", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(ax.get_ylim()[1] * 1.12, 1))
        if axis == 0:
            ax.legend(loc="upper left", fontsize=8, ncol=2)

    all_ax = fig.add_subplot(grids[1, 0])
    all_ax.axis("off")
    all_ax.set_title("GRU · todas las ventanas de test", fontweight="bold", loc="left")
    cells = []
    for row in rows:
        for name, label, _ in MODELS[:2]:
            rmse, mae = row[name]["rmse_px"], row[name]["mae_px"]
            cells.append(
                [
                    f"{row['drop'] * 100:g}%",
                    label.format(**report),
                    f"{rmse[0]:.3f}",
                    f"{rmse[1]:.3f}",
                    f"{mae[0]:.3f}",
                    f"{mae[1]:.3f}",
                ]
            )
    table = all_ax.table(
        cellText=cells,
        colLabels=["Pérdida", "Modelo", "RMSE X", "RMSE Y", "MAE X", "MAE Y"],
        colWidths=[0.11, 0.33, 0.14, 0.14, 0.12, 0.12],
        cellLoc="center",
        loc="upper center",
        bbox=[0, 0.20, 1, 0.72],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    all_ax.text(
        0,
        0.09,
        "RMSE y MAE en píxeles. Incluye ventanas vacías.",
        fontsize=9,
        transform=all_ax.transAxes,
    )

    info_ax = fig.add_subplot(grids[1, 1])
    info_ax.axis("off")
    info_ax.set_title("Cobertura y muestras", fontweight="bold", loc="left")
    cells = [
        [
            f"{r['drop'] * 100:g}%",
            f"{r['common_coverage'] * 100:.1f}%",
            f"{r['common_samples_across_seeds']:,}",
            f"{r['samples_across_seeds']:,}",
            f"{r['empty_fraction'] * 100:.1f}%",
        ]
        for r in rows
    ]
    table = info_ax.table(
        cellText=cells,
        colLabels=["Pérdida", "Cobertura", "Comunes", "Total", "Vacías"],
        cellLoc="center",
        loc="upper center",
        bbox=[0, 0.53, 1, 0.36],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    info_ax.text(
        0,
        0.43,
        "Comunes: ventanas donde los cuatro modelos pueden estimar.\n"
        "Los conteos suman semillas; no son grabaciones distintas.\n"
        "AR reiniciados por ventana, calibrados solo en entrenamiento.\n"
        "Las máscaras se generan por ventana, subventana y polaridad.\n"
        "No se calculó MAE de AR para el subconjunto común.",
        fontsize=9,
        va="top",
        linespacing=1.5,
        transform=info_ax.transAxes,
    )
    fig.suptitle(
        f"Comparación en test · {report['window_us'] / 1000:g} ms · "
        f"máximo {report['max_events']} eventos · datasets {', '.join(map(str, report['test_ids']))}",
        fontsize=15,
        fontweight="bold",
    )
    return fig


def seed_table(report):
    headers = ["Pérdida", "Semilla", "Total", "Comunes", "Cobertura", "Vacías"]
    for _, label, _ in MODELS:
        label = label.format(**report)
        headers.extend([f"{label} RMSE X común", f"{label} RMSE Y común"])
    for _, label, _ in MODELS[:2]:
        label = label.format(**report)
        headers.extend(
            [
                f"{label} RMSE X total",
                f"{label} RMSE Y total",
                f"{label} MAE X total",
                f"{label} MAE Y total",
            ]
        )
    rows = []
    for entry in report["results"]:
        total, common = entry["total"], entry["common_samples"]
        row = [
            f"{entry['drop'] * 100:g}%",
            str(entry["seed"]),
            str(total),
            str(common),
            f"{common / total * 100:.2f}%",
            str(entry["empty"]),
        ]
        for name, _, _ in MODELS:
            values = entry[f"common_{name}_rmse_px"]
            if values is None:
                row.extend(["—", "—"])
            else:
                row.extend(f"{v:.4f}" for v in values)
        for name, _, _ in MODELS[:2]:
            row.extend(
                f"{v:.4f}" for metric in ("rmse_px", "mae_px") for v in entry[name][metric]
            )
        rows.append(row)
    return headers, rows


def show_dashboard(report, csv_path):
    from PySide6 import QtCore, QtWidgets
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QMainWindow()
    window.setWindowTitle("Test GRU y AR · comparación por densidad")
    tabs = QtWidgets.QTabWidget()
    window.setCentralWidget(tabs)

    summary = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(summary)
    canvas = FigureCanvasQTAgg(make_figure(report))
    layout.addWidget(NavigationToolbar2QT(canvas, window))
    layout.addWidget(canvas)
    tabs.addTab(summary, "Resumen")

    def add_table(title, description, headers, rows):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        label = QtWidgets.QLabel(description)
        label.setWordWrap(True)
        layout.addWidget(label)
        table = QtWidgets.QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.setItem(i, j, QtWidgets.QTableWidgetItem(str(value)))
        table.resizeColumnsToContents()
        layout.addWidget(table)
        tabs.addTab(page, title)

    headers, rows = seed_table(report)
    add_table(
        "Por semilla",
        "RMSE común usa solo ventanas donde los cuatro modelos estiman; "
        "RMSE y MAE total de cada GRU incluyen todas las ventanas.",
        headers,
        rows,
    )
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames
        rows = [[row[name] for name in headers] for row in reader]
    add_table(
        "Por shard",
        "Datos originales por shard y semilla: SSE = suma de errores cuadrados; "
        "SAE = suma de errores absolutos. El sufijo common indica el subconjunto común.",
        headers,
        rows,
    )
    window.showMaximized()
    QtCore.QTimer.singleShot(0, lambda: print("Dashboard Qt listo.", flush=True))
    return app.exec()


def main():
    parser = argparse.ArgumentParser(description="Dashboard Qt de la comparacion GRU y AR.")
    parser.add_argument("--informe", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--guardar", type=Path, help="Guardar resumen como PNG en vez de abrir Qt"
    )
    args = parser.parse_args()
    report = load_report(args.informe)
    if args.guardar:
        if args.guardar.exists():
            parser.error("El archivo de salida ya existe.")
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        figure = make_figure(report)
        FigureCanvasAgg(figure)
        figure.savefig(args.guardar, dpi=150)
        print(f"Resumen: {args.guardar}")
    else:
        csv_path = args.informe.with_suffix(".csv")
        if not csv_path.is_file():
            parser.error(f"No existe el CSV detallado: {csv_path}")
        return show_dashboard(report, csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
