import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { datasets, models } from "../api/client";
import TimeSeriesPlot from "../components/TimeSeriesPlot";
import MetricsCard from "../components/MetricsCard";
import StepResponseMatrix from "../components/StepResponseMatrix";
import type { Dataset, StepResponseResult } from "../types";

const SS_METHODS = ["N4SID", "MOESP", "CVA"];
const PARSIM_METHODS = ["PARSIM-K", "PARSIM-S", "PARSIM-P"];
const IO_METHODS = ["FIR", "ARX", "ARMAX"];
type MethodCategory = "ss" | "parsim" | "io";

function getCategory(method: string): MethodCategory {
  if (SS_METHODS.includes(method)) return "ss";
  if (PARSIM_METHODS.includes(method)) return "parsim";
  return "io";
}

const fieldStyle = { width: "100%", padding: "6px 8px", fontSize: 13, borderRadius: 4, border: "1px solid #ccc" };
const labelStyle = { fontSize: 12, color: "#666", display: "block" as const, marginBottom: 4 };
const smallLabelStyle = { fontSize: 11, color: "#888", display: "block" as const, marginBottom: 2 };

export default function Modeling() {
  const queryClient = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [method, setMethod] = useState("N4SID");
  const [centering, setCentering] = useState("None");
  const [modelName, setModelName] = useState("");

  // SS parameters
  const [ssF, setSsF] = useState(20);
  const [ssP, setSsP] = useState(20);
  const [fixedOrder, setFixedOrder] = useState<number | undefined>(undefined);
  const [dRequired, setDRequired] = useState(false);
  const [aStability, setAStability] = useState(false);
  const [pkBReval, setPkBReval] = useState(false);
  const [ic, setIc] = useState<string | undefined>(undefined);
  const [orderMin, setOrderMin] = useState(1);
  const [orderMax, setOrderMax] = useState(10);

  // IO parameters
  const [naOrd, setNaOrd] = useState([0, 5]);
  const [nbOrd, setNbOrd] = useState([1, 5]);
  const [ncOrd, setNcOrd] = useState([0, 5]);
  const [delaysRange, setDelaysRange] = useState([0, 5]);
  const [maxIterations, setMaxIterations] = useState(200);
  // Fixed orders for IO (used when IC is not set)
  const [arxNa, setArxNa] = useState(1);
  const [arxNb, setArxNb] = useState(1);
  const [arxDelay, setArxDelay] = useState(0);
  const [armaxNa, setArmaxNa] = useState(1);
  const [armaxNb, setArmaxNb] = useState(1);
  const [armaxNc, setArmaxNc] = useState(1);
  const [armaxDelay, setArmaxDelay] = useState(0);
  const [firNb, setFirNb] = useState(1);
  const [firDelay, setFirDelay] = useState(0);

  const { data: datasetList = [] } = useQuery({
    queryKey: ["datasets"],
    queryFn: datasets.list,
  });

  const cat = getCategory(method);

  const identifyMutation = useMutation({
    mutationFn: () => {
      const req: Record<string, unknown> = {
        dataset_id: selectedId!,
        method,
        centering,
        name: modelName || `${method}-${selectedId}`,
        IC: ic || null,
      };

      if (cat === "ss" || cat === "parsim") {
        req.SS_f = ssF;
        req.SS_fixed_order = fixedOrder ?? null;
        req.SS_D_required = dRequired;
        req.SS_A_stability = aStability;
        req.SS_orders = [orderMin, orderMax];
        if (cat === "parsim") {
          req.SS_p = ssP;
          req.SS_PK_B_reval = pkBReval;
        }
      } else {
        // IO methods
        req.max_iterations = maxIterations;
        if (ic) {
          // Order selection mode
          req.na_ord = naOrd;
          req.nb_ord = nbOrd;
          req.nc_ord = ncOrd;
          req.delays = delaysRange;
        } else {
          // Fixed order mode
          if (method === "FIR") {
            req.FIR_orders = [firNb, firDelay];
          } else if (method === "ARX") {
            req.ARX_orders = [arxNa, arxNb, arxDelay];
          } else if (method === "ARMAX") {
            req.ARMAX_orders = [armaxNa, armaxNb, armaxNc, armaxDelay];
          }
        }
      }

      return models.identify(req as any);
    },
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: ["models"] });
      setSimModelId(result.id);
    },
  });

  const [simModelId, setSimModelId] = useState<number | null>(null);

  const simMutation = useMutation({
    mutationFn: () => models.simulate(simModelId!, { dataset_id: selectedId! }),
  });

  const latestModel = identifyMutation.data;

  const { data: stepResponseData, isLoading: stepResponseLoading } = useQuery<StepResponseResult>({
    queryKey: ["step-response", latestModel?.id],
    queryFn: () => models.stepResponse(latestModel!.id),
    enabled: !!latestModel,
  });

  return (
    <div>
      <h1 style={{ fontSize: 20, marginBottom: 16 }}>System Identification</h1>

      <div style={{ display: "flex", gap: 20 }}>
        {/* Config panel */}
        <div style={{ width: 300, flexShrink: 0 }}>
          <div style={{ background: "white", borderRadius: 8, boxShadow: "0 1px 3px rgba(0,0,0,0.1)", padding: 16 }}>
            <div style={{ marginBottom: 12 }}>
              <label style={labelStyle}>Dataset</label>
              <select value={selectedId ?? ""} onChange={(e) => setSelectedId(Number(e.target.value) || null)} style={fieldStyle}>
                <option value="">Select dataset...</option>
                {datasetList.map((ds: Dataset) => (
                  <option key={ds.id} value={ds.id}>{ds.name}</option>
                ))}
              </select>
            </div>

            <div style={{ marginBottom: 12 }}>
              <label style={labelStyle}>Model Name</label>
              <input type="text" value={modelName} onChange={(e) => setModelName(e.target.value)} placeholder="Optional" style={fieldStyle} />
            </div>

            <div style={{ marginBottom: 12 }}>
              <label style={labelStyle}>Method</label>
              <select value={method} onChange={(e) => setMethod(e.target.value)} style={fieldStyle}>
                <optgroup label="Subspace (State-Space)">
                  {SS_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                </optgroup>
                <optgroup label="PARSIM (State-Space)">
                  {PARSIM_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                </optgroup>
                <optgroup label="Input-Output">
                  {IO_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                </optgroup>
              </select>
            </div>

            <div style={{ marginBottom: 12 }}>
              <label style={labelStyle}>Centering</label>
              <select value={centering} onChange={(e) => setCentering(e.target.value)} style={fieldStyle}>
                <option value="None">None</option>
                <option value="MeanVal">Mean Value</option>
                <option value="InitVal">Initial Value</option>
              </select>
            </div>

            {/* ── SS / PARSIM parameters ── */}
            {(cat === "ss" || cat === "parsim") && (
              <>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Future Horizon (SS_f)</label>
                  <input type="number" value={ssF} onChange={(e) => setSsF(Number(e.target.value))} style={fieldStyle} />
                </div>

                {cat === "parsim" && (
                  <div style={{ marginBottom: 12 }}>
                    <label style={labelStyle}>Past Horizon (SS_p)</label>
                    <input type="number" value={ssP} onChange={(e) => setSsP(Number(e.target.value))} style={fieldStyle} />
                  </div>
                )}

                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Fixed Order (leave empty for auto)</label>
                  <input type="number" value={fixedOrder ?? ""} placeholder="Auto"
                    onChange={(e) => setFixedOrder(e.target.value ? Number(e.target.value) : undefined)} style={fieldStyle} />
                </div>

                {!fixedOrder && (
                  <>
                    <div style={{ marginBottom: 12 }}>
                      <label style={labelStyle}>Info Criterion</label>
                      <select value={ic ?? ""} onChange={(e) => setIc(e.target.value || undefined)} style={fieldStyle}>
                        <option value="">None (threshold)</option>
                        <option value="AIC">AIC</option>
                        <option value="AICc">AICc</option>
                        <option value="BIC">BIC</option>
                      </select>
                    </div>
                    {ic && (
                      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>Min Order</label>
                          <input type="number" value={orderMin} onChange={(e) => setOrderMin(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>Max Order</label>
                          <input type="number" value={orderMax} onChange={(e) => setOrderMax(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                      </div>
                    )}
                  </>
                )}

                <div style={{ display: "flex", gap: 12, marginBottom: 16, fontSize: 13, flexWrap: "wrap" }}>
                  <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                    <input type="checkbox" checked={dRequired} onChange={(e) => setDRequired(e.target.checked)} />
                    D matrix
                  </label>
                  {cat === "ss" && (
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={aStability} onChange={(e) => setAStability(e.target.checked)} />
                      Force A stable
                    </label>
                  )}
                  {method === "PARSIM-K" && (
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={pkBReval} onChange={(e) => setPkBReval(e.target.checked)} />
                      B recalc
                    </label>
                  )}
                </div>
              </>
            )}

            {/* ── IO method parameters ── */}
            {cat === "io" && (
              <>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Info Criterion (for order selection)</label>
                  <select value={ic ?? ""} onChange={(e) => setIc(e.target.value || undefined)} style={fieldStyle}>
                    <option value="">None (fixed orders)</option>
                    <option value="AIC">AIC</option>
                    <option value="AICc">AICc</option>
                    <option value="BIC">BIC</option>
                  </select>
                </div>

                {ic ? (
                  /* Order range mode */
                  <>
                    {method !== "FIR" && (
                      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>na min</label>
                          <input type="number" value={naOrd[0]} onChange={(e) => setNaOrd([Number(e.target.value), naOrd[1]])}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>na max</label>
                          <input type="number" value={naOrd[1]} onChange={(e) => setNaOrd([naOrd[0], Number(e.target.value)])}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                      </div>
                    )}
                    <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                      <div style={{ flex: 1 }}>
                        <label style={smallLabelStyle}>nb min</label>
                        <input type="number" value={nbOrd[0]} onChange={(e) => setNbOrd([Number(e.target.value), nbOrd[1]])}
                          style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                      </div>
                      <div style={{ flex: 1 }}>
                        <label style={smallLabelStyle}>nb max</label>
                        <input type="number" value={nbOrd[1]} onChange={(e) => setNbOrd([nbOrd[0], Number(e.target.value)])}
                          style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                      </div>
                    </div>
                    {method === "ARMAX" && (
                      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>nc min</label>
                          <input type="number" value={ncOrd[0]} onChange={(e) => setNcOrd([Number(e.target.value), ncOrd[1]])}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>nc max</label>
                          <input type="number" value={ncOrd[1]} onChange={(e) => setNcOrd([ncOrd[0], Number(e.target.value)])}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                      </div>
                    )}
                    <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                      <div style={{ flex: 1 }}>
                        <label style={smallLabelStyle}>delay min</label>
                        <input type="number" value={delaysRange[0]} onChange={(e) => setDelaysRange([Number(e.target.value), delaysRange[1]])}
                          style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                      </div>
                      <div style={{ flex: 1 }}>
                        <label style={smallLabelStyle}>delay max</label>
                        <input type="number" value={delaysRange[1]} onChange={(e) => setDelaysRange([delaysRange[0], Number(e.target.value)])}
                          style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                      </div>
                    </div>
                  </>
                ) : (
                  /* Fixed order mode */
                  <>
                    {method === "FIR" && (
                      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>nb</label>
                          <input type="number" value={firNb} onChange={(e) => setFirNb(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>delay</label>
                          <input type="number" value={firDelay} onChange={(e) => setFirDelay(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                      </div>
                    )}
                    {method === "ARX" && (
                      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>na</label>
                          <input type="number" value={arxNa} onChange={(e) => setArxNa(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>nb</label>
                          <input type="number" value={arxNb} onChange={(e) => setArxNb(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                        <div style={{ flex: 1 }}>
                          <label style={smallLabelStyle}>delay</label>
                          <input type="number" value={arxDelay} onChange={(e) => setArxDelay(Number(e.target.value))}
                            style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                        </div>
                      </div>
                    )}
                    {method === "ARMAX" && (
                      <>
                        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                          <div style={{ flex: 1 }}>
                            <label style={smallLabelStyle}>na</label>
                            <input type="number" value={armaxNa} onChange={(e) => setArmaxNa(Number(e.target.value))}
                              style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                          </div>
                          <div style={{ flex: 1 }}>
                            <label style={smallLabelStyle}>nb</label>
                            <input type="number" value={armaxNb} onChange={(e) => setArmaxNb(Number(e.target.value))}
                              style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                          </div>
                        </div>
                        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                          <div style={{ flex: 1 }}>
                            <label style={smallLabelStyle}>nc</label>
                            <input type="number" value={armaxNc} onChange={(e) => setArmaxNc(Number(e.target.value))}
                              style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                          </div>
                          <div style={{ flex: 1 }}>
                            <label style={smallLabelStyle}>delay</label>
                            <input type="number" value={armaxDelay} onChange={(e) => setArmaxDelay(Number(e.target.value))}
                              style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                          </div>
                        </div>
                      </>
                    )}
                  </>
                )}

                {method === "ARMAX" && (
                  <div style={{ marginBottom: 12 }}>
                    <label style={labelStyle}>Max Iterations</label>
                    <input type="number" value={maxIterations} onChange={(e) => setMaxIterations(Number(e.target.value))} style={fieldStyle} />
                  </div>
                )}
              </>
            )}

            <button onClick={() => identifyMutation.mutate()}
              disabled={!selectedId || identifyMutation.isPending}
              style={{ width: "100%", padding: "10px", background: "#1f77b4", color: "white", border: "none", borderRadius: 6, cursor: "pointer", fontSize: 14, fontWeight: 600 }}>
              {identifyMutation.isPending ? "Identifying..." : "Run Identification"}
            </button>

            {identifyMutation.isError && (
              <div style={{ color: "#d62728", marginTop: 8, fontSize: 13 }}>
                Error: {(identifyMutation.error as Error).message}
              </div>
            )}
          </div>

          {/* Simulate button */}
          {latestModel && cat !== "io" && (
            <div style={{ marginTop: 16 }}>
              <button onClick={() => simMutation.mutate()}
                disabled={simMutation.isPending}
                style={{ width: "100%", padding: "8px", background: "#2ca02c", color: "white", border: "none", borderRadius: 4, cursor: "pointer", fontSize: 13 }}>
                {simMutation.isPending ? "Simulating..." : "Simulate Model"}
              </button>
            </div>
          )}
        </div>

        {/* Results area */}
        <div style={{ flex: 1 }}>
          {/* Model info */}
          {latestModel && (
            <div style={{ display: "flex", gap: 16, marginBottom: 20, flexWrap: "wrap" }}>
              <MetricsCard
                title={`${latestModel.name} (order ${latestModel.order})`}
                metrics={[
                  { label: "Method", value: latestModel.method },
                  { label: "Order", value: latestModel.order },
                  ...(latestModel.metrics.rmse
                    ? (latestModel.metrics.rmse as number[]).map((v: number, i: number) => ({
                        label: `RMSE ch${i}`,
                        value: v.toFixed(4),
                      }))
                    : []),
                  ...(latestModel.metrics.r_squared
                    ? (latestModel.metrics.r_squared as number[]).map((v: number, i: number) => ({
                        label: `R\u00b2 ch${i}`,
                        value: v.toFixed(4),
                        good: v > 0.8,
                      }))
                    : []),
                  ...(latestModel.metrics.fit_percent
                    ? (latestModel.metrics.fit_percent as number[]).map((v: number, i: number) => ({
                        label: `Fit% ch${i}`,
                        value: `${v.toFixed(1)}%`,
                        good: v > 70,
                      }))
                    : []),
                  ...(latestModel.metrics.max_eigenvalue !== undefined && latestModel.metrics.max_eigenvalue !== null
                    ? [{ label: "Max |eig(A)|", value: (latestModel.metrics.max_eigenvalue as number).toFixed(4), good: (latestModel.metrics.max_eigenvalue as number) < 1.0 }]
                    : []),
                ]}
              />
            </div>
          )}

          {/* Step response matrix */}
          {stepResponseLoading && latestModel && (
            <div style={{ padding: 16, color: "#888", fontSize: 13 }}>Computing step response...</div>
          )}
          {stepResponseData && (
            <div style={{ marginBottom: 20 }}>
              <StepResponseMatrix data={stepResponseData} />
            </div>
          )}

          {/* Simulation plot */}
          {simMutation.data && (
            <div style={{ background: "white", borderRadius: 8, boxShadow: "0 1px 3px rgba(0,0,0,0.1)", padding: 16 }}>
              <TimeSeriesPlot
                data={{
                  ...Object.fromEntries(
                    simMutation.data.columns.map((col: string) => [
                      `${col} (actual)`,
                      simMutation.data.y_actual[col],
                    ])
                  ),
                  ...Object.fromEntries(
                    simMutation.data.columns.map((col: string) => [
                      `${col} (predicted)`,
                      simMutation.data.y_predicted[col],
                    ])
                  ),
                }}
                title="Model Simulation"
                height={450}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
