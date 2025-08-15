import imgkit
import cv2
import torch


def format_html_table(html_div):
    html = f"""
            <!DOCTYPE html>
            <html lang="en">
            <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>kpi</title>
            <style>
              .centered-title {{
                text-align: center;
              }}
              table {{
                width: 100%;
                border-collapse: collapse;
              }}
              th, td {{
                border: 1px solid black;
                padding: 12px;
                text-align: center;
              }}
              th {{
                background-color: #f4f4f4;
                font-weight: bold;
              }}
              tr:nth-child(even) {{
                background-color: #f9f9f9;
              }}
              tr:hover {{
                background-color: #f1f1f1;
              }}
            </style>
            </head>
            <body>
            {html_div}
            </body>
            </html>
            """
    return html


def html_to_img_tensor(html_file, img_file):
    imgkit.from_file(html_file, img_file)
    img = cv2.imread(img_file)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img_tensor = torch.tensor(img, dtype=torch.float32)
    img_tensor = img_tensor.permute(2, 0, 1)
    return img_tensor
