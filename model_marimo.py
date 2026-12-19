import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ###Projekt Kask
    """)


@app.cell
def _():
    from ultralytics import YOLO

    model = YOLO("best.pt")

    results = model.predict(source = "kazg.png", conf = 0.25, save = True ,exist_ok = True)


@app.cell
def _(mo):
    import os

    wybor = mo.ui.dropdown(os.listdir("runs/detect/predict"))
    wybor
    return (wybor,)


@app.cell
def _(mo, wybor):
    mo.image(f"runs/detect/predict/{wybor.value}") if wybor.value else None


if __name__ == "__main__":
    app.run()
