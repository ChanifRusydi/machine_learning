#!/bin/bash
# straight running python script
# python -m http.server
# npm run serve
# python3 gui_app.py
# sudo systemctl stop gdm
# sudo loginctl terminate-seat seat0
# xinit

# make sure model weights are present (skips files that already match; no-op offline if present)
/home/jetson/machine_learning/scripts/get_models.sh || echo "WARNING: could not fetch/verify model weights"

streamlit run /home/jetson/machine_learning/streamlit_app/streamlit_app.py --server.headless true
firefox http://localhost:8501

 