import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { datasets, models } from "../api/client";
import TimeSeriesPlot from "../components/TimeSeriesPlot";
import MetricsCard from "../components/MetricsCard";
import StepResponseMatrix from "../components/StepResponseMatrix";
import TFParamsTable from "../components/TFParamsTable";
import type { Dataset, StepResponseResult, TFPairParams } from "../types";

// ── Method categories ────────────────────────────────────────────────────
const TF_METHODS = ["FOPDT", "SOPDT"];
const IO_METHODS = ["FIR", "ARX", "ARMAX"];
const SS_METHODS = ["N4SID", "MOESP", "CVA"];
const PARSIM_METHODS = ["PARSIM-K", "PARSIM-S", "PARSIM-P"];
// All subspace and NN methods are used through the tab UI
// const SUBSPACE_METHODS = [...SS_METHODS, ...PARSIM_METHODS];

type TabKey = "tf" | "timeseries" | "subspace" | "nn";

const TABS: { key: TabKey; label: string }[] = [
  { key: "tf", label: "Transfer Function" },
  { key: "timeseries", label: "Time Series" },
  { key: "subspace", label: "Subspace" },
  { key: "nn", label: "Neural Network" },
];

const fieldStyle = { width: "100%", padding: "6px 8px", fontSize: 13, borderRadius: 4, border: "1px solid #ccc" };
const labelStyle: React.CSSProperties = { fontSize: 12, color: "#666", display: "block", marginBottom: 4 };
const smallLabelStyle: React.CSSProperties = { fontSize: 11, color: "#888", display: "block", marginBottom: 2 };

export default function Modeling() {
  const queryClient = useQueryClient();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>("tf");
  const [modelName, setModelName] = useState("");
  const [centering, setCentering] = useState("None");

  // Training/validation split
  const [trainRatio, setTrainRatio] = useState(0.8);

  // ── Transfer Function params ──
  const [tfMethod, setTfMethod] = useState("FOPDT");

  // ── Time Series (IO) params ──
  const [ioMethod, setIoMethod] = useState("FIR");
  const [ic, setIc] = useState<string | undefined>(undefined);
  const [naOrd, setNaOrd] = useState([0, 5]);
  const [nbOrd, setNbOrd] = useState([1, 5]);
  const [ncOrd, setNcOrd] = useState([0, 5]);
  const [delaysRange, setDelaysRange] = useState([0, 5]);
  const [maxIterations, setMaxIterations] = useState(200);
  const [arxNa, setArxNa] = useState(1);
  const [arxNb, setArxNb] = useState(1);
  const [arxDelay, setArxDelay] = useState(0);
  const [armaxNa, setArmaxNa] = useState(1);
  const [armaxNb, setArmaxNb] = useState(1);
  const [armaxNc, setArmaxNc] = useState(1);
  const [armaxDelay, setArmaxDelay] = useState(0);
  const [firNb, setFirNb] = useState(1);
  const [firDelay, setFirDelay] = useState(0);

  // ── Subspace (SS) params ──
  const [ssMethod, setSsMethod] = useState("N4SID");
  const [ssF, setSsF] = useState(20);
  const [ssP, setSsP] = useState(20);
  const [fixedOrder, setFixedOrder] = useState<number | undefined>(undefined);
  const [dRequired, setDRequired] = useState(false);
  const [aStability, setAStability] = useState(false);
  const [pkBReval, setPkBReval] = useState(false);
  const [ssIc, setSsIc] = useState<string | undefined>(undefined);
  const [orderMin, setOrderMin] = useState(1);
  const [orderMax, setOrderMax] = useState(10);

  // ── Neural Network params ──
  const [nnHiddenLayers, setNnHiddenLayers] = useState(1);
  const [nnNeurons, setNnNeurons] = useState(10);
  const [nnEpochs, setNnEpochs] = useState(200);
  const [nnNa, setNnNa] = useState(2);
  const [nnNb, setNnNb] = useState(2);

  const { data: datasetList = [] } = useQuery({
    queryKey: ["datasets"],
    queryFn: datasets.list,
  });

  const selectedDataset = datasetList.find((ds: Dataset) => ds.id === selectedId);
  const totalSamples = selectedDataset?.n_rows ?? 0;
  const trainSamples = Math.round(totalSamples * trainRatio);
  const validSamples = totalSamples - trainSamples;

  // ── Build the active method string ──
  function getActiveMethod(): string {
    switch (activeTab) {
      case "tf": return tfMethod;
      case "timeseries": return ioMethod;
      case "subspace": return ssMethod;
      case "nn": return "NN";
    }
  }

  const identifyMutation = useMutation({
    mutationFn: () => {
      const method = getActiveMethod();
      const req: Record<string, unknown> = {
        dataset_id: selectedId!,
        method,
        centering,
        name: modelName || `${method}-${selectedId}`,
        train_ratio: trainRatio,
      };

      if (activeTab === "subspace") {
        const isParsim = PARSIM_METHODS.includes(ssMethod);
        req.IC = ssIc || null;
        req.SS_f = ssF;
        req.SS_fixed_order = fixedOrder ?? null;
        req.SS_D_required = dRequired;
        req.SS_A_stability = aStability;
        req.SS_orders = [orderMin, orderMax];
        if (isParsim) {
          req.SS_p = ssP;
          req.SS_PK_B_reval = pkBReval;
        }
      } else if (activeTab === "timeseries") {
        req.IC = ic || null;
        req.max_iterations = maxIterations;
        if (ic) {
          req.na_ord = naOrd;
          req.nb_ord = nbOrd;
          req.nc_ord = ncOrd;
          req.delays = delaysRange;
        } else {
          if (ioMethod === "FIR") req.FIR_orders = [firNb, firDelay];
          else if (ioMethod === "ARX") req.ARX_orders = [arxNa, arxNb, arxDelay];
          else if (ioMethod === "ARMAX") req.ARMAX_orders = [armaxNa, armaxNb, armaxNc, armaxDelay];
        }
      } else if (activeTab === "nn") {
        req.nn_hidden_layers = nnHiddenLayers;
        req.nn_neurons = nnNeurons;
        req.nn_epochs = nnEpochs;
        req.nn_na = nnNa;
        req.nn_nb = nnNb;
      }
      // TF methods: no extra params needed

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

  // ── Extract TF params from model config ──
  const tfParams: Record<string, TFPairParams> | null =
    latestModel?.config?.tf_params ? (latestModel.config.tf_params as Record<string, TFPairParams>) : null;

  // ── Determine if train/valid split is active ──
  const hasSplit = trainRatio < 1.0;

  return (
    <div>
      <h1 style={{ fontSize: 20, marginBottom: 16 }}>System Identification</h1>

      <div style={{ display: "flex", gap: 20 }}>
        {/* Config panel */}
        <div style={{ width: 320, flexShrink: 0 }}>
          <div style={{ background: "white", borderRadius: 8, boxShadow: "0 1px 3px rgba(0,0,0,0.1)", padding: 16 }}>
            {/* Dataset selector */}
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
              <label style={labelStyle}>Centering</label>
              <select value={centering} onChange={(e) => setCentering(e.target.value)} style={fieldStyle}>
                <option value="None">None</option>
                <option value="MeanVal">Mean Value</option>
                <option value="InitVal">Initial Value</option>
              </select>
            </div>

            {/* Training/Validation Split Slider */}
            <div style={{ marginBottom: 16 }}>
              <label style={labelStyle}>
                Training / Validation Split
              </label>
              <input
                type="range"
                min={0.5}
                max={1.0}
                step={0.05}
                value={trainRatio}
                onChange={(e) => setTrainRatio(Number(e.target.value))}
                style={{ width: "100%" }}
              />
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "#888" }}>
                <span>Train: {Math.round(trainRatio * 100)}% ({trainSamples})</span>
                <span>Valid: {Math.round((1 - trainRatio) * 100)}% ({validSamples})</span>
              </div>
            </div>

            {/* ── Tabs ── */}
            <div style={{ display: "flex", borderBottom: "2px solid #e0e0e0", marginBottom: 12 }}>
              {TABS.map((tab) => (
                <button
                  key={tab.key}
                  onClick={() => setActiveTab(tab.key)}
                  style={{
                    flex: 1,
                    padding: "8px 4px",
                    fontSize: 11,
                    fontWeight: activeTab === tab.key ? 700 : 400,
                    color: activeTab === tab.key ? "#1f77b4" : "#888",
                    background: "none",
                    border: "none",
                    borderBottom: activeTab === tab.key ? "2px solid #1f77b4" : "2px solid transparent",
                    cursor: "pointer",
                    marginBottom: -2,
                  }}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            {/* ── Tab: Transfer Function ── */}
            {activeTab === "tf" && (
              <div>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Type</label>
                  <select value={tfMethod} onChange={(e) => setTfMethod(e.target.value)} style={fieldStyle}>
                    {TF_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                  </select>
                </div>
                <div style={{ fontSize: 12, color: "#888", padding: "4px 0 8px" }}>
                  {tfMethod === "FOPDT"
                    ? "G(s) = Kp·e^(-θs) / (τs + 1) — 3 params per pair"
                    : "G(s) = Kp·e^(-θs) / (τ²s² + 2ζτs + 1) — 4 params per pair"}
                </div>
              </div>
            )}

            {/* ── Tab: Time Series (IO) ── */}
            {activeTab === "timeseries" && (
              <>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Method</label>
                  <select value={ioMethod} onChange={(e) => setIoMethod(e.target.value)} style={fieldStyle}>
                    {IO_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                  </select>
                </div>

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
                  <>
                    {ioMethod !== "FIR" && (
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
                    {ioMethod === "ARMAX" && (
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
                  <>
                    {ioMethod === "FIR" && (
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
                    {ioMethod === "ARX" && (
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
                    {ioMethod === "ARMAX" && (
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

                {ioMethod === "ARMAX" && (
                  <div style={{ marginBottom: 12 }}>
                    <label style={labelStyle}>Max Iterations</label>
                    <input type="number" value={maxIterations} onChange={(e) => setMaxIterations(Number(e.target.value))} style={fieldStyle} />
                  </div>
                )}
              </>
            )}

            {/* ── Tab: Subspace ── */}
            {activeTab === "subspace" && (
              <>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Method</label>
                  <select value={ssMethod} onChange={(e) => setSsMethod(e.target.value)} style={fieldStyle}>
                    <optgroup label="Subspace (State-Space)">
                      {SS_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                    </optgroup>
                    <optgroup label="PARSIM (State-Space)">
                      {PARSIM_METHODS.map((m) => <option key={m} value={m}>{m}</option>)}
                    </optgroup>
                  </select>
                </div>

                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Future Horizon (SS_f)</label>
                  <input type="number" value={ssF} onChange={(e) => setSsF(Number(e.target.value))} style={fieldStyle} />
                </div>

                {PARSIM_METHODS.includes(ssMethod) && (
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
                      <select value={ssIc ?? ""} onChange={(e) => setSsIc(e.target.value || undefined)} style={fieldStyle}>
                        <option value="">None (threshold)</option>
                        <option value="AIC">AIC</option>
                        <option value="AICc">AICc</option>
                        <option value="BIC">BIC</option>
                      </select>
                    </div>
                    {ssIc && (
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
                  {SS_METHODS.includes(ssMethod) && (
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={aStability} onChange={(e) => setAStability(e.target.checked)} />
                      Force A stable
                    </label>
                  )}
                  {ssMethod === "PARSIM-K" && (
                    <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
                      <input type="checkbox" checked={pkBReval} onChange={(e) => setPkBReval(e.target.checked)} />
                      B recalc
                    </label>
                  )}
                </div>
              </>
            )}

            {/* ── Tab: Neural Network ── */}
            {activeTab === "nn" && (
              <>
                <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                  <div style={{ flex: 1 }}>
                    <label style={smallLabelStyle}>Output Lags (na)</label>
                    <input type="number" value={nnNa} min={1} onChange={(e) => setNnNa(Number(e.target.value))}
                      style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <label style={smallLabelStyle}>Input Lags (nb)</label>
                    <input type="number" value={nnNb} min={1} onChange={(e) => setNnNb(Number(e.target.value))}
                      style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
                  <div style={{ flex: 1 }}>
                    <label style={smallLabelStyle}>Hidden Layers</label>
                    <input type="number" value={nnHiddenLayers} min={1} max={5} onChange={(e) => setNnHiddenLayers(Number(e.target.value))}
                      style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                  </div>
                  <div style={{ flex: 1 }}>
                    <label style={smallLabelStyle}>Neurons / Layer</label>
                    <input type="number" value={nnNeurons} min={1} onChange={(e) => setNnNeurons(Number(e.target.value))}
                      style={{ ...fieldStyle, padding: "4px 8px", fontSize: 12 }} />
                  </div>
                </div>
                <div style={{ marginBottom: 12 }}>
                  <label style={labelStyle}>Max Epochs</label>
                  <input type="number" value={nnEpochs} min={1} onChange={(e) => setNnEpochs(Number(e.target.value))} style={fieldStyle} />
                </div>
                <div style={{ fontSize: 11, color: "#888", padding: "4px 0 8px" }}>
                  MLP with ReLU activation, MSE loss, early stopping (patience=15).
                  {trainRatio < 1.0 ? "" : " Set train ratio < 1.0 for validation metrics."}
                </div>
              </>
            )}

            <button onClick={() => identifyMutation.mutate()}
              disabled={!selectedId || identifyMutation.isPending}
              style={{
                width: "100%", padding: "10px", background: "#1f77b4", color: "white",
                border: "none", borderRadius: 6, cursor: "pointer", fontSize: 14, fontWeight: 600,
                opacity: (!selectedId || identifyMutation.isPending) ? 0.6 : 1,
              }}>
              {identifyMutation.isPending ? "Identifying..." : "Run Identification"}
            </button>

            {identifyMutation.isError && (
              <div style={{ color: "#d62728", marginTop: 8, fontSize: 13 }}>
                Error: {(identifyMutation.error as Error).message}
              </div>
            )}
          </div>

          {/* Simulate button */}
          {latestModel && activeTab === "subspace" && (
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
          {/* Model info / metrics */}
          {latestModel && (
            <div style={{ display: "flex", gap: 16, marginBottom: 20, flexWrap: "wrap" }}>
              <MetricsCard
                title={`${latestModel.name} (order ${latestModel.order})`}
                metrics={[
                  { label: "Method", value: latestModel.method },
                  { label: "Order", value: latestModel.order },
                  ...(hasSplit ? [
                    { label: "Train Size", value: latestModel.config?.train_size as number ?? trainSamples },
                    { label: "Valid Size", value: latestModel.config?.valid_size as number ?? validSamples },
                  ] : []),
                  ...(latestModel.metrics.rmse
                    ? (latestModel.metrics.rmse as number[]).map((v: number, i: number) => ({
                        label: `RMSE ch${i}`,
                        value: v.toFixed(4),
                      }))
                    : []),
                  ...(latestModel.metrics.r_squared
                    ? (latestModel.metrics.r_squared as number[]).map((v: number, i: number) => ({
                        label: `R\u00b2 ch${i}`,
                        value: typeof v === "number" ? v.toFixed(4) : String(v),
                        good: typeof v === "number" ? v > 0.8 : undefined,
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
                  // NN-specific metrics
                  ...(latestModel.metrics.train_mse !== undefined
                    ? [{ label: "Train MSE", value: (latestModel.metrics.train_mse as number).toFixed(6) }]
                    : []),
                  ...(latestModel.metrics.final_val_loss !== undefined && latestModel.metrics.final_val_loss !== null
                    ? [{ label: "Val Loss", value: (latestModel.metrics.final_val_loss as number).toFixed(6) }]
                    : []),
                  ...(latestModel.metrics.epochs_trained !== undefined
                    ? [{ label: "Epochs", value: latestModel.metrics.epochs_trained as number }]
                    : []),
                ]}
              />
            </div>
          )}

          {/* TF Parameters Table */}
          {tfParams && latestModel && (
            <div style={{ marginBottom: 20 }}>
              <TFParamsTable
                params={tfParams}
                modelType={latestModel.method as "FOPDT" | "SOPDT"}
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
