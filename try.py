import h5py
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from tensorflow import keras
import io
import sys

def browse_h5_file():
    """Open and browse any HDF5 (.h5) dataset."""
    filepath = filedialog.askopenfilename(filetypes=[("HDF5 files", "*.h5")])
    if filepath:
        tree.delete(*tree.get_children())
        try:
            with h5py.File(filepath, "r") as f:
                def explore(name, obj):
                    tree.insert("", "end", text=name, values=[str(type(obj))])
                f.visititems(explore)
        except Exception as e:
            messagebox.showerror("Error", f"Could not open file:\n{e}")

def browse_keras_model():
    """Open a Keras .h5 or .keras model and display summary."""
    filepath = filedialog.askopenfilename(
        filetypes=[("Keras Models", "*.h5 *.keras")]
    )
    if filepath:
        try:
            model = keras.models.load_model(filepath)
            
            # Capture model summary as text
            stream = io.StringIO()
            sys.stdout = stream
            model.summary()
            sys.stdout = sys.__stdout__
            
            summary_text = stream.getvalue()
            
            # Show in popup window
            summary_window = tk.Toplevel(root)
            summary_window.title("Keras Model Summary")
            
            text_widget = tk.Text(summary_window, wrap="word", width=100, height=30)
            text_widget.insert("1.0", summary_text)
            text_widget.config(state="disabled")
            text_widget.pack(fill="both", expand=True)
        except Exception as e:
            messagebox.showerror("Error", f"Could not load Keras model:\n{e}")

# GUI setup
root = tk.Tk()
root.title("HDF5 & Keras Viewer")

frame = ttk.Frame(root, padding=10)
frame.pack(fill="both", expand=True)

btn1 = ttk.Button(frame, text="Open .h5 Dataset", command=browse_h5_file)
btn1.pack(pady=5, fill="x")

btn2 = ttk.Button(frame, text="Open Keras Model (.h5 / .keras)", command=browse_keras_model)
btn2.pack(pady=5, fill="x")

tree = ttk.Treeview(frame, columns=("Type",), show="tree headings")
tree.heading("#0", text="Dataset/Group Name")
tree.heading("Type", text="Object Type")
tree.pack(fill="both", expand=True)

root.mainloop()
