from dotenv import load_dotenv
from uuid import uuid4
from graph import Graph

import gradio as gr
import logging

class Main:

    def __init__(self):
        load_dotenv(override = True)
        self.graph = Graph()
        logging.basicConfig(level = logging.INFO)

    def create_session(self):
        return str(uuid4())

    def chat(self, history, state, mode):
        user_message = history[-1]['content'][0]['text']
        for response in self.graph.invoke(user_message, state, mode):
            yield history + [gr.ChatMessage(role = "assistant", content = response)]

    def main(self):
        with gr.Blocks() as ui:
            state = gr.State(value = self.create_session())
            bot = gr.Chatbot(layout = "panel", height = 500)

            with gr.Row():
                mode = gr.Dropdown(
                    value = "NORMAL", 
                    choices = ["NORMAL", "THINKING", "WEB_SEARCH"], 
                    label = None,
                    scale = 0,
                    container = False
                )
                msg = gr.Textbox(container = False, placeholder = "Type your message...")

            msg.submit(
                fn = lambda message, history: ("", history + [gr.ChatMessage(role = "user", content = message)]),
                inputs = [msg, bot],
                outputs = [msg, bot]
            ).then(
                fn = self.chat,
                inputs = [bot, state, mode],
                outputs = [bot]
            )

        ui.launch(theme = gr.themes.Monochrome())


if __name__ == "__main__":
    main = Main()
    main.main()