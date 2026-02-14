import Plot from "react-plotly.js";
import type { StepResponseResult } from "@/types";

interface StepResponseMatrixProps {
  data: StepResponseResult;
  height?: number;
}

const COLORS = ["#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"];

export default function StepResponseMatrix({ data, height = 200 }: StepResponseMatrixProps) {
  const { time, responses, mv_names, cv_names } = data;
  const nRows = mv_names.length;   // inputs (MVs)
  const nCols = cv_names.length;   // outputs (CVs)

  if (nRows === 0 || nCols === 0) return null;

  const gap = 0.06;
  const topMargin = 0.06; // space for column headers

  // Compute domain helpers
  const usableX = 1 - gap * (nCols - 1);
  const cellW = usableX / nCols;
  const usableY = (1 - topMargin) - gap * (nRows - 1);
  const cellH = usableY / nRows;

  const traces: any[] = [];
  const layout: any = {
    height: height * nRows + 60,
    margin: { l: 80, r: 20, t: 40, b: 40 },
    showlegend: false,
    annotations: [],
  };

  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const idx = r * nCols + c + 1;
      const xAxisKey = `xaxis${idx}`;
      const yAxisKey = `yaxis${idx}`;
      const xRef = `x${idx}`;
      const yRef = `y${idx}`;

      // Compute domain for this cell
      const xStart = c * (cellW + gap);
      const xEnd = xStart + cellW;
      // Rows go top-down: row 0 at the top
      const yEnd = (1 - topMargin) - r * (cellH + gap);
      const yStart = yEnd - cellH;

      const mvName = mv_names[r];
      const cvName = cv_names[c];
      const values = responses[mvName]?.[cvName] ?? [];

      traces.push({
        x: time,
        y: values,
        type: "scatter",
        mode: "lines",
        xaxis: xRef,
        yaxis: yRef,
        line: { color: COLORS[r % COLORS.length], width: 1.5 },
        hovertemplate: `${mvName} → ${cvName}<br>t=%{x:.2f}<br>y=%{y:.4f}<extra></extra>`,
      });

      // X-axis: only show labels on the bottom row
      layout[xAxisKey] = {
        domain: [xStart, xEnd],
        anchor: yRef,
        showticklabels: r === nRows - 1,
        tickfont: { size: 9 },
        ...(r === nRows - 1 ? { title: { text: "Time", font: { size: 10 } } } : {}),
      };

      // Y-axis: only show title on the leftmost column
      layout[yAxisKey] = {
        domain: [yStart, yEnd],
        anchor: xRef,
        tickfont: { size: 9 },
        ...(c === 0 ? { title: { text: mvName, font: { size: 10 } } } : {}),
      };

      // Column headers as annotations (above the top row)
      if (r === 0) {
        layout.annotations.push({
          text: `<b>${cvName}</b>`,
          x: (xStart + xEnd) / 2,
          y: 1,
          xref: "paper",
          yref: "paper",
          showarrow: false,
          font: { size: 11 },
          xanchor: "center",
          yanchor: "bottom",
        });
      }
    }
  }

  return (
    <div style={{ background: "white", borderRadius: 8, boxShadow: "0 1px 3px rgba(0,0,0,0.1)", padding: 16 }}>
      <h3 style={{ fontSize: 14, fontWeight: 600, marginBottom: 8, color: "#333" }}>Unit Step Response</h3>
      <Plot
        data={traces}
        layout={layout}
        config={{ responsive: true, displaylogo: false }}
        style={{ width: "100%" }}
      />
    </div>
  );
}
