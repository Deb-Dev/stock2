# IONQ CNN Model Training Guide

## Current Status
- **Data Collected**: 15/21 trading days (71.4%)
- **Total Bars**: 5,850 market hours bars
- **Ready for**: Feature engineering and model training

## Pipeline Phases to Execute

### Phase 2: Feature Engineering
Build features from raw data:
```bash
python -m src.features.build_features --symbol IONQ
```

### Phase 3: Label Generation
Generate labels for training:
```bash
python -m src.labels.generate_labels --symbol IONQ
```

### Phase 5: Baseline Models (Gatekeeper)
Train baseline models to validate signal quality:
```bash
python -m src.models.baselines --symbol IONQ
```
**Note**: CNN training will only proceed if baseline AUC > 0.52

### Phase 6: CNN Model Training
Train the CNN model:
```bash
python -m src.models.cnn --symbol IONQ
```

## Alternative: Use Web Interface

You can also execute these phases through the web interface:
1. Go to http://localhost:8000
2. Navigate to "Pipeline" tab
3. Select IONQ
4. Click each phase button in order:
   - Build Features
   - Generate Labels
   - Train Baselines
   - Train CNN

## Expected Output

After Phase 6, you should have:
- Trained CNN model saved in `experiments/models/IONQ/`
- Model metrics (AUC, precision, recall, F1)
- Model ready for backtesting

## Next Steps After Training

Once CNN is trained:
- Phase 7: Probability Calibration (optional)
- Phase 8: Backtesting on September 3, 2025
- Phase 9: Portfolio-level backtesting
