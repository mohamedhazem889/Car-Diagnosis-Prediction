# OBD-II Diagnostic Agent

AI-powered vehicle diagnostics using a multimodal fusion model (EfficientNet-B0 + GRU) and a LangChain agent with MiMo v2.5.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT LAYER                              │
│  1. Vehicle Info (make/model/year)                          │
│  2. Engine Audio (.wav) or Mic Recording                    │
│  3. OBD Data: Manual Input or Image Upload (Vision LLM)     │
│  4. Optional: DTC Code                                      │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                 PREPROCESSING                               │
│  Audio: Load → Resample 16kHz → MelSpec(128 mels)           │
│         → AmplitudeToDB → MinMax Norm → 3 channels          │
│  OBD: StandardScaler transform                              │
│  Image: Vision LLM → JSON extraction                        │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                 FUSION MODEL                                │
│  Audio Branch: EfficientNet-B0(pretrained) + CBAM → 512     │
│  OBD Branch: FC→GRU→LN→FC → 128                             │
│  Cross Attention: audio_proj + obd_proj → 512               │
│  Gated Fusion: gate*audio + (1-gate)*obd → 7 classes        │
│  Output: sigmoid (multi-label) + MC-Dropout uncertainty     │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│              LANGCHAIN AGENT (MiMo v2.5)                    │
│  Tools: search_knowledge_base, analyze_dtc_code,            │
│         check_obd_safety_rules, validate_vehicle_info       │
│  Agent investigates each predicted fault                    │
│  Produces structured diagnosis                              │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                    OUTPUT                                    │
│  Diagnosis Card: Problem + Reasoning + Fix + Confidence     │
│  Safety Alert + Investigation Log                           │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **Multimodal Fusion Model**: EfficientNet-B0 (audio) + GRU (OBD) + Cross-Modal Attention
- **LangChain Agent**: Powered by MiMo v2.5 (OpenAI-compatible API)
- **Vision LLM**: Upload OBD scanner or dashboard photos to extract sensor readings
- **RAG System**: Web scraping for DTC codes + knowledge base retrieval
- **Safety Rules**: Automatic threshold checks for critical sensor values
- **Bilingual UI**: Arabic/English support with dark/light themes
- **MC-Dropout Uncertainty**: Model confidence estimation

## Setup

```bash
cd obd_langchain_agent
pip install -r requirements.txt

# Configure API key in .env
cp .env.example .env
# Edit .env with your MiMo API key

# Run the app
streamlit run app.py
```

## Project Structure

```
obd_langchain_agent/
├── app.py                      # Streamlit web interface
├── agent.py                    # LangChain agent with MiMo v2.5
├── config.py                   # Configuration
├── requirements.txt
├── .env                        # API keys (not committed)
├── .gitignore
├── weights/
│   └── best_fusion_model _fixed.pt   # Trained fusion model
├── data/
│   ├── fallback_dtc_kb.json    # Fallback DTC knowledge base
│   └── fusion_model_metadata.json  # Model metadata (scaler, thresholds)
├── rag/
│   ├── __init__.py
│   ├── scraper.py              # DTC web scraper
│   ├── retriever.py            # Knowledge base retriever
│   └── data/                   # Scraped data storage
└── tools/
    ├── __init__.py
    ├── fusion_model_tool.py    # Fusion model inference
    ├── knowledge_base_tool.py  # RAG knowledge base search
    ├── obd_rules_tool.py       # Safety threshold rules
    ├── vehicle_info_tool.py    # Vehicle make/model parser
    ├── dtc_analysis_tool.py    # DTC code analyzer
    └── vision_tool.py          # Vision LLM for image extraction
```

## Model Details

| Component | Architecture |
|-----------|--------------|
| Audio Branch | EfficientNet-B0 (pretrained) + CBAM → 512 embedding |
| OBD Branch | FC(18→64) → GRU(64) → LN → FC(64→128) → 128 embedding |
| Cross Attention | 128-dim, 1 head |
| Fusion Gate | sigmoid(FC(640→512)) |
| Classifier | FC(640→256) → ReLU → Dropout → FC(256→7) → sigmoid |
| Loss | Focal Loss (alpha=0.25, gamma=2.0) |
| Output | 7-class multi-label (sigmoid activation) |

## Fault Classes

| Class | Description |
|-------|-------------|
| battery | Battery/charging system faults |
| brakes | Braking system faults |
| ignition | Ignition/misfire faults |
| normal | No fault detected |
| oil | Oil pressure/lubrication faults |
| power_steering | Power steering faults |
| serpentine_belt | Serpentine belt faults |

## License

Graduation Project
