import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from htm.bindings.sdr import SDR
from htm.bindings.algorithms import SpatialPooler, TemporalMemory, Predictor
from htm.algorithms import AnomalyLikelihood
from htm.bindings.encoders import ScalarEncoder

# ==========================================
# 1. MODULAR HTM CLASS (Production Quality)
# ==========================================
class HTMSequenceMiner:
    def __init__(self, params):
        """
        Initializes the HTM pipeline components.
        """
        self.params = params
        
        # Scalar Encoder: Converts numbers to Sparse Distributed Representations (SDR)
        self.encoder = ScalarEncoder(
            n=params['n'], 
            w=params['w'], 
            minval=params['min_val'], 
            maxval=params['max_val'], 
            clipInput=True
        )
        
        # Spatial Pooler (SP): Identifies spatial patterns and maintains sparsity
        self.sp = SpatialPooler(
            inputDimensions=(params['n'],),
            columnDimensions=(params['columnCount'],),
            potentialPct=0.8,
            globalInhibition=True,
            sparseThreshold=0.1,
            synPermConnected=0.1,
            boostStrength=1.0
        )
        
        # Temporal Memory (TM): Learns sequences and temporal context
        self.tm = TemporalMemory(
            columnDimensions=(params['columnCount'],),
            cellsPerColumn=params['cellsPerColumn'],
            activationThreshold=8,
            initialPerm=0.21,
            connectedPerm=0.3,
            minThreshold=5,
            maxNewSynapseCount=20
        )
        
        # Predictor and Anomaly Helper
        self.predictor = Predictor(steps=[1])
        self.prob_helper = AnomalyLikelihood()

    def process_record(self, value, learn=True):
        """
        Processes a single data point through the full HTM pipeline.
        """
        # A. Encoding
        input_sdr = self.encoder.encode(value)
        
        # B. Spatial Pooling
        active_columns = SDR(self.sp.getColumnDimensions())
        self.sp.compute(input_sdr, learn, active_columns)
        
        # C. Temporal Memory
        self.tm.compute(active_columns, learn=learn)
        
        # D. Get Metrics
        anomaly_score = self.tm.getAnomalyScore()
        
        # E. Prediction (1-step ahead)
        self.predictor.learn(0, active_columns, int(value))
        prediction = self.predictor.predict(0).get(1, value)
        
        return prediction, anomaly_score

# ==========================================
# 2. DATA GENERATION (Task 1)
# ==========================================
def create_multivariate_dataset(n=10000):
    """
    Generates a non-stationary dataset with 10k+ observations, 
    including noise and injected anomalies.
    """
    np.random.seed(42)
    time = np.linspace(0, 500, n)
    
    # Base Signal (Sine wave + Trend)
    base = 50 + 20 * np.sin(time * 0.1) + (time * 0.02)
    noise = np.random.normal(0, 2, n)
    data = base + noise
    
    # Inject Anomalies (Sudden spikes and drops)
    data[3000:3050] += 60  # Point anomaly
    data[7500:7600] = 10   # Contextual anomaly (flatline)
    
    return data

# ==========================================
# 3. EXECUTION & EVALUATION (Tasks 3, 4, 5)
# ==========================================
def main():
    # Model Hyperparameters
    parameters = {
        'n': 500,           # SDR size
        'w': 21,            # Bits set to 1
        'min_val': 0, 
        'max_val': 150,
        'columnCount': 2048, 
        'cellsPerColumn': 32
    }
    
    # Load Data
    raw_data = create_multivariate_dataset()
    htm_model = HTMSequenceMiner(parameters)
    
    predictions = []
    anomaly_scores = []
    
    print("Training HTM on Streaming Data...")
    for val in raw_data:
        pred, score = htm_model.process_record(val)
        predictions.append(pred)
        anomaly_scores.append(score)
    
    # Calculate Benchmarks (RMSE)
    # Note: HTM starts with high error as it learns from scratch (online learning)
    rmse = np.sqrt(np.mean((raw_data[100:] - predictions[99:-1])**2))
    print(f"HTM Training Complete. Post-warmup RMSE: {rmse:.4f}")

    # Visualization
    plt.figure(figsize=(14, 8))
    
    plt.subplot(2, 1, 1)
    plt.plot(raw_data, label='Actual Data', color='steelblue', alpha=0.8)
    plt.plot(predictions, label='HTM Prediction', color='orange', linestyle='--', alpha=0.6)
    plt.title("HTM Time Series Prediction (Online Learning)")
    plt.legend()
    
    plt.subplot(2, 1, 2)
    plt.fill_between(range(len(anomaly_scores)), anomaly_scores, color='red', alpha=0.3)
    plt.axhline(y=0.9, color='black', linestyle=':', label='Threshold')
    plt.title("HTM Anomaly Detection Score")
    plt.legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
