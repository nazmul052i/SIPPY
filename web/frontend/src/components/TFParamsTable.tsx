import type { TFPairParams } from "@/types";

interface TFParamsTableProps {
  params: Record<string, TFPairParams>;
  modelType: "FOPDT" | "SOPDT";
}

export default function TFParamsTable({ params, modelType }: TFParamsTableProps) {
  const entries = Object.entries(params);
  if (entries.length === 0) return null;

  const hasSopdt = modelType === "SOPDT";

  return (
    <div
      style={{
        background: "white",
        borderRadius: 8,
        padding: 16,
        boxShadow: "0 1px 3px rgba(0,0,0,0.1)",
      }}
    >
      <h3 style={{ margin: "0 0 12px", fontSize: 14, color: "#666" }}>
        {modelType} Parameters
      </h3>
      <div style={{ overflowX: "auto" }}>
        <table
          style={{
            width: "100%",
            borderCollapse: "collapse",
            fontSize: 13,
          }}
        >
          <thead>
            <tr style={{ borderBottom: "2px solid #e0e0e0" }}>
              <th style={thStyle}>MV → CV</th>
              <th style={thStyle}>Kp (Gain)</th>
              <th style={thStyle}>&tau; (Time Const.)</th>
              <th style={thStyle}>&theta; (Dead Time)</th>
              {hasSopdt && <th style={thStyle}>&zeta; (Damping)</th>}
              <th style={thStyle}>Fit %</th>
            </tr>
          </thead>
          <tbody>
            {entries.map(([key, p]) => {
              const fitGood = p.fit_percent > 70;
              return (
                <tr key={key} style={{ borderBottom: "1px solid #f0f0f0" }}>
                  <td style={tdStyle}>{key}</td>
                  <td style={tdNumStyle}>{p.Kp.toFixed(4)}</td>
                  <td style={tdNumStyle}>{p.tau.toFixed(4)}</td>
                  <td style={tdNumStyle}>{p.theta.toFixed(4)}</td>
                  {hasSopdt && (
                    <td style={tdNumStyle}>
                      {p.zeta !== undefined ? p.zeta.toFixed(4) : "—"}
                    </td>
                  )}
                  <td
                    style={{
                      ...tdNumStyle,
                      fontWeight: 600,
                      color: fitGood ? "#2ca02c" : "#d62728",
                    }}
                  >
                    {p.fit_percent.toFixed(1)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const thStyle: React.CSSProperties = {
  textAlign: "left",
  padding: "6px 10px",
  fontSize: 12,
  color: "#888",
  fontWeight: 500,
};

const tdStyle: React.CSSProperties = {
  padding: "6px 10px",
  color: "#333",
};

const tdNumStyle: React.CSSProperties = {
  padding: "6px 10px",
  color: "#333",
  textAlign: "right",
  fontFamily: "monospace",
};
