import torch
from torch import nn
from fonctions import one_hot, one_hot_vecteur
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import banque_image as bi
from torch.utils.data import DataLoader, TensorDataset

input_size = 784  # Nombre de pixels de l'image
output_size = 10  # Nombre de classes à prédire
alpha = 0.001
batch_size = 64  # Taille du batch pour l'entraînement

########################### DATA PREPARATION ###########################
X_data, Y_data = bi.charger_donnees()
Y_data = one_hot_vecteur(Y_data)
X_data = torch.from_numpy(X_data).type(torch.float)
Y_data = torch.from_numpy(Y_data).type(torch.float)

X_train, X_test, y_train, y_test = train_test_split(X_data, Y_data, test_size=0.2, random_state=42)

# Création des DataLoader
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)




############################ MODEL DEFINITION ###########################
class NumberPrediction(nn.Module):
    def __init__(self):
        super().__init__() 
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_size, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=output_size)
        )

    def forward(self, x : torch.Tensor):
        return self.linear_layer_stack(x)

numberPrediction = NumberPrediction()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params= numberPrediction.parameters(), lr=alpha)


############################# FONTION D'AIDE ############################
def prediction(y):
    return torch.softmax(y, dim=1).argmax(dim=1)

def one_hot(y):
    return torch.from_numpy(one_hot_vecteur(y)).type(torch.float)

def accuracy(y_true, y_pred):
    return (y_true.argmax(dim=1) == y_pred.argmax(dim=1)).float().mean() * 100

def confusion_matrix(y_true, y_pred):
    """
    Calcule la matrice de confusion.
    y_true : vecteur des vraies étiquettes
    y_pred : vecteur des étiquettes prédites
    Retourne une matrice de confusion de taille (10, 10)
    """
    y_true = y_true.argmax(dim=1)  # Convertir les étiquettes one-hot en indices
    num_classes = 10
    conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int32)

    for i in range(len(y_true)):
            conf_matrix[y_true[i], y_pred[i]] += 1

    # Affichage de la matrice de confusion
    plt.figure(figsize=(8, 6))
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Matrice de Confusion')
    plt.colorbar()
    plt.xlabel('Étiquettes Prédites')
    plt.ylabel('Étiquettes Vraies')
    plt.show()
    return conf_matrix



############################## TRAINING LOOP ############################
epoques = 10
for epoque in range(epoques):
    numberPrediction.train()

    for X_train, y_train in train_loader:
        y_logits = numberPrediction(X_train)
        y_pred = prediction(y_logits)

        loss = loss_fn(y_logits, y_train)
        acc = accuracy(y_true=y_train,
                          y_pred=one_hot(y_pred))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    #test
    numberPrediction.eval()
    with torch.inference_mode():
        test_logits = numberPrediction(X_test)
        test_pred = prediction(test_logits)

        loss_test = loss_fn(test_logits, y_test)
        test_acc = accuracy(y_true=y_test,
                            y_pred=one_hot(test_pred))

        print(f"Epoch: {epoque} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test Loss: {loss_test:.5f}, Test Acc: {test_acc:.2f}%") 
 
    if epoque == epoques-1:
        print("Matrice de confusion :")
        confusion_matrix(y_true=y_test, y_pred=test_pred)
