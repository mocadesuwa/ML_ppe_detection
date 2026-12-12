"use strict";

(() => {
  interface Elements {
    training: HTMLElement;
    "curve-run": HTMLSelectElement;
    "curve-metric": HTMLSelectElement;
    "curve-epoch": HTMLInputElement;
    "epoch-reader": HTMLElement;
    "epoch-value": HTMLElement;
    "comparison-table": HTMLElement;
    "table-hint": HTMLElement;
    "training-chart": SVGSVGElement;
    "curve-caption": HTMLElement;
    "training-error": HTMLElement;
    "experiment-rows": HTMLElement;
    "data-count": HTMLElement;
    "split-counts": HTMLElement;
    "comparison-counts": HTMLElement;
    "development-correct": HTMLElement;
    "development-wearing": HTMLElement;
    "test-correct": HTMLElement;
    "test-wearing": HTMLElement;
    "data-breakdown": HTMLElement;
    experiments: HTMLElement;
    "data-details": HTMLElement;
  }

  interface Counts {
    not_wearing_goggles: number;
    wearing_goggles: number;
  }

  interface HistoryRow {
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_top1: number;
  }

  type HistoryField = "train_loss" | "val_loss" | "val_top1";

  interface ClassifierRun {
    id: string;
    title: string;
    training_crops: number;
    history: HistoryRow[];
  }

  interface Variant {
    id: string;
    title: string;
    located: number;
    wearing_correct: number;
    not_wearing_correct: number;
    false_wearing: number;
    excluded_rejected: number;
  }

  interface TrainingSummary {
    format_version: number;
    published_variant: string;
    crop_counts: Record<"train" | "val", Counts>;
    classifier_runs: ClassifierRun[];
    development: Counts & {
      excluded: number;
      variants: Variant[];
    };
    historical_test: {
      images: number;
      correct: number;
      wearing_images: number;
      wearing_correct: number;
    };
  }

  function element<K extends keyof Elements>(id: K): Elements[K];
  function element(id: string): HTMLElement;
  function element(id: string): HTMLElement {
    return document.getElementById(id)!;
  }

  const percentage = (value: number) => (value * 100).toFixed(2) + "%";
  const svgNamespace = "http://www.w3.org/2000/svg";
  let summary: TrainingSummary | null = null;

  function svgElement(tag: string, attributes: Record<string, string | number>, text?: string | number) {
    const node = document.createElementNS(svgNamespace, tag);
    for (const [key, value] of Object.entries(attributes)) {
      node.setAttribute(key, String(value));
    }
    if (text !== undefined) {
      node.textContent = String(text);
    }
    return node;
  }

  function drawCurve() {
    if (!summary || element("training").hidden) {
      return;
    }
    const run = summary.classifier_runs.find((item) => item.id === element("curve-run").value)!;
    const loss = element("curve-metric").value === "loss";
    const series: Array<[HistoryField, string, string]> = loss
      ? [["train_loss", "训练损失", "#7d8498"], ["val_loss", "验证损失", "#31efb8"]]
      : [["val_top1", "验证 Top-1", "#31efb8"]];
    const maximum = loss
      ? Math.max(...run.history.flatMap((row) => [row.train_loss, row.val_loss])) * 1.1
      : 1;
    const chart = element("training-chart");
    const slider = element("curve-epoch");
    slider.max = String(run.history.length);
    const selected = run.history[slider.valueAsNumber - 1];
    const values = loss
      ? `训练损失 ${selected.train_loss.toFixed(4)} · 验证损失 ${selected.val_loss.toFixed(4)}`
      : `验证 Top-1 ${percentage(selected.val_top1)}`;
    const reading = `第 ${selected.epoch} 轮 · ${values}`;
    element("epoch-value").textContent = reading;
    slider.setAttribute("aria-valuetext", reading);
    element("epoch-reader").hidden = false;
    const width = Math.max(230, chart.getBoundingClientRect().width);
    chart.setAttribute("viewBox", "0 0 " + width + " 240");
    chart.replaceChildren();
    chart.setAttribute("aria-label", run.title + (loss ? "训练与验证损失" : "验证 Top-1"));
    const x = (epoch: number) => 48 + (epoch - 1) * (width - 68) / Math.max(1, run.history.length - 1);
    const y = (value: number) => 191 - value / maximum * 163;
    for (let tick = 0; tick <= 4; tick++) {
      const value = maximum * tick / 4;
      chart.append(svgElement("line", {
        x1: 48, x2: width - 20, y1: y(value), y2: y(value),
        stroke: "#2c2f37", "stroke-width": 1, "stroke-dasharray": "2 4",
      }));
      chart.append(svgElement("text", {
        x: 37, y: y(value) + 4, "text-anchor": "end", class: "chart-label",
      }, loss ? value.toFixed(2) : `${Math.round(value * 100)}%`));
    }
    chart.append(svgElement("line", {
      x1: x(selected.epoch), x2: x(selected.epoch), y1: 20, y2: 191,
      stroke: "#9aa3b4", "stroke-dasharray": "3 3",
    }));
    for (const [field, title, color] of series) {
      const points = run.history.map((row) => `${x(row.epoch)},${y(row[field])}`).join(" ");
      if (!loss) {
        const first = run.history[0];
        const last = run.history[run.history.length - 1];
        chart.append(svgElement("polygon", {
          points: `${x(first.epoch)},191 ${points} ${x(last.epoch)},191`,
          fill: "rgba(49, 239, 184, 0.1)", stroke: "none",
        }));
      }
      chart.append(svgElement("polyline", {points, fill: "none", stroke: color, "stroke-width": 2.5}));
      for (const row of run.history) {
        const active = row === selected;
        const dot = svgElement("circle", {
          cx: x(row.epoch), cy: y(row[field]), r: active ? 5 : 3, fill: color,
          stroke: active ? "#ffffff" : "none", "stroke-width": 1.5,
        });
        const value = loss ? row[field].toFixed(4) : percentage(row[field]);
        dot.append(svgElement("title", {}, `第${row.epoch}轮 · ${title} ${value}`));
        chart.append(dot);
      }
    }
    const labelStep = Math.ceil(run.history.length / (width < 360 ? 4 : 6));
    for (const row of run.history) {
      if (row.epoch !== 1 && row.epoch % labelStep !== 0 && row.epoch !== run.history.length) {
        continue;
      }
      chart.append(svgElement("text", {
        x: x(row.epoch), y: 211, "text-anchor": "middle", class: "chart-label",
      }, row.epoch));
    }
    chart.append(svgElement("text", {
      x: width / 2, y: 231, "text-anchor": "middle", class: "chart-label",
    }, "训练轮次 / epoch"));
    const scope = `${run.training_crops} 张训练裁剪 · ${run.history.length} 轮`;
    element("curve-caption").textContent = loss
      ? `${scope}。灰色为训练损失，青色为验证损失。`
      : `${scope}。Top-1 按最高分选类，未计入整图找脸和 0.70 拒判门槛。`;
  }

  function renderSummary(data: TrainingSummary) {
    if (data.format_version !== 2) {
      throw new Error("训练摘要版本不匹配");
    }
    const development = data.development;
    const current = development.variants.find((variant) => variant.id === data.published_variant)!;
    const total = development.wearing_goggles + development.not_wearing_goggles;
    const totals = Object.entries(data.crop_counts).map(([name, counts]) => ({
      name,
      ...counts,
      total: counts.not_wearing_goggles + counts.wearing_goggles,
    }));
    const splitNames: Record<string, string> = {train: "训练", val: "验证"};
    element("data-count").textContent = totals.reduce((sum, item) => sum + item.total, 0) + " 张";
    element("split-counts").textContent = totals.map((item) => `${splitNames[item.name]} ${item.total}`).join(" / ");
    element("comparison-counts").textContent = `${total} 张整图 + ${development.excluded} 张排除图`;
    element("development-correct").textContent = `${current.wearing_correct + current.not_wearing_correct}/${total}`;
    element("development-wearing").textContent = `佩戴判对 ${current.wearing_correct}/${development.wearing_goggles}`;
    const test = data.historical_test;
    element("test-correct").textContent = `${test.correct}/${test.images}`;
    element("test-wearing").textContent = `佩戴判对 ${test.wearing_correct}/${test.wearing_images} · 已封存`;
    for (const run of data.classifier_runs) {
      const option = document.createElement("option");
      option.value = run.id;
      option.textContent = run.title;
      element("curve-run").append(option);
    }
    for (const variant of development.variants) {
      const row = document.createElement("tr");
      if (variant.id === data.published_variant) {
        row.className = "selected-run";
      }
      const values = [
        variant.title, `${variant.located}/${total}`,
        `${variant.wearing_correct + variant.not_wearing_correct}/${total}`,
        `${variant.wearing_correct}/${development.wearing_goggles}`,
        `${variant.not_wearing_correct}/${development.not_wearing_goggles}`,
        variant.false_wearing, `${variant.excluded_rejected}/${development.excluded}`,
      ];
      for (const value of values) {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.append(cell);
      }
      element("experiment-rows").append(row);
    }
    for (const item of totals) {
      const box = document.createElement("p");
      const title = document.createElement("strong");
      title.textContent = `${splitNames[item.name]}裁剪 · ${item.total} 张`;
      const detail = document.createElement("span");
      detail.textContent = `未佩戴 ${item.not_wearing_goggles} / 佩戴 ${item.wearing_goggles}`;
      box.append(title, detail);
      element("data-breakdown").append(box);
    }
    summary = data;
    drawCurve();
  }

  const panelButtons = document.querySelectorAll<HTMLButtonElement>(".support-toggle");
  for (const button of panelButtons) {
    button.addEventListener("click", () => {
      const expand = button.getAttribute("aria-expanded") !== "true";
      for (const otherButton of panelButtons) {
        const active = otherButton === button && expand;
        const panel = element(String(otherButton.getAttribute("aria-controls")));
        otherButton.setAttribute("aria-expanded", String(active));
        panel.hidden = !active;
      }
      drawCurve();
    });
  }

  const table = element("comparison-table");
  const tableObserver = new ResizeObserver(() => {
    const scrollable = table.scrollWidth > table.clientWidth;
    element("table-hint").hidden = !scrollable;
    table.tabIndex = scrollable ? 0 : -1;
  });
  tableObserver.observe(table);
  tableObserver.observe(element("experiment-rows"));

  element("curve-epoch").addEventListener("input", drawCurve);
  element("curve-run").addEventListener("change", drawCurve);
  element("curve-metric").addEventListener("change", drawCurve);
  window.addEventListener("resize", drawCurve);
  fetch("/training-summary.json")
    .then((response) => {
      if (!response.ok) {
        throw new Error("训练摘要未就绪");
      }
      return response.json() as Promise<TrainingSummary>;
    })
    .then(renderSummary)
    .catch(() => {
      element("training-error").textContent = "训练记录暂时无法读取，请检查应用文件是否完整。识别服务状态见页面右上角。";
      element("training-error").hidden = false;
    });
})();
