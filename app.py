import gradio as gr
import os
import glob

def get_images(folder_path):
    """Retrieve all png images from a specific folder."""
    pattern = os.path.join(folder_path, '*.png')
    images = glob.glob(pattern)
    images.sort()
    return images

def create_ui():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    eda_images = get_images(os.path.join(base_dir, "outputs", "eda"))
    results_images = get_images(os.path.join(base_dir, "outputs", "results"))

    with gr.Blocks(title="Resultados da Detecção de Fraudes", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 🔍 Dashboard de Detecção de Anomalias Financeiras
            Visualize os resultados da análise exploratória e da execução do modelo XGBoost.
            """
        )
        
        with gr.Tabs():
            with gr.TabItem("📊 Análise Exploratória (EDA)"):
                gr.Markdown("Estes gráficos mostram as distribuições e correlações no conjunto de dados, bem como os padrões comuns das transações diárias.")
                gr.Gallery(
                    value=eda_images, 
                    columns=2, 
                    show_label=False, 
                    object_fit="contain",
                    height=800
                )
                
            with gr.TabItem("🎯 Resultados do Modelo"):
                gr.Markdown("As métricas de avaliação do modelo XGBoost construído, matriz de confusão e características mais importantes que definiram a fraude.")
                gr.Gallery(
                    value=results_images, 
                    columns=2, 
                    show_label=False, 
                    object_fit="contain",
                    height=800
                )

    return demo

if __name__ == "__main__":
    demo = create_ui()
    print("Iniciando a interface do Gradio...")
    demo.launch(server_name="127.0.0.1", inbrowser=True)
