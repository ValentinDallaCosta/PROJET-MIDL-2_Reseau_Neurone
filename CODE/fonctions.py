import numpy as np
from banque_image import *

#############################
### Fonction d'activation ###
#############################
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return sigmoid(x) * (1 - sigmoid(x))

def fonction_activation(matrix):
    """
    Applique la fonction sigmoïde à chaque élément de la matrice.
    matrix : matrice d'entrée
    """
    return sigmoid(matrix)  # Application de la fonction sigmoïde à chaque élément de la matrice


#################################
####  Fonction Somme pondérée ###
#################################
def somme_ponderee(A,W,B):
    """
    Calcule la somme pondérée des entrées.
    W : matrice des poids (taille : input_size x 10)
    A : matrice des activations (taille : nombre d'exemples x input_size)
    B : vecteur des biais (taille : 1 x 10)
    """
    return np.dot(A, W) + B  # Somme pondérée pour chaque exemple

########################
### Fonction de coût ###
########################
def cout_mse(X, Y):
    """
    Fonction de coût pour le réseau de neurones.
    X : matrice d'entrée 
    Y : vecteur des étiquettes (taille : nombre d'exemples)
    """
    cout = 1/2 * np.sum((X-Y)**2)
    return cout

def cout_mse_derivative(X, Y):
    """
    Dérivée de la fonction de coût pour le réseau de neurones.
    X : matrice d'entrée 
    Y : vecteur des étiquettes (taille : nombre d'exemples)
    """
    return X - Y  # Dérivée du coût par rapport à la sortie du réseau

################################################
### Fonction de vectorisation de l'étiquette ###
################################################
def one_hot(y):
    """
    Transforme un entier en vecteur one-hot.
    y : entier représentant l'étiquette (0 à 9)
    Retourne un vecteur de taille 10 avec un 1 à la position de l'étiquette et des 0 ailleurs.
    """
    vecteur_etiquette = np.zeros(10)
    vecteur_etiquette[y] = 1
    return vecteur_etiquette

def one_hot_vecteur(Y):
    """
    Transforme un vecteur d'entiers en matrice one-hot.
    Y : vecteur d'entiers représentant les étiquettes (0 à 9)
    Retourne une matrice de taille (nombre d'exemples x 10) avec des 1 à la position de l'étiquette et des 0 ailleurs.
    """
    return np.array([one_hot(y) for y in Y])

#####################################################
### Fonctions de création des paramètres initiaux ###
#####################################################
def initialiser_poids(taille_couches):
    """
    Initialise les poids du réseau de neurones.
    Utilise la méthode de Xavier pour l'initialisation.
    taille_couches : liste contenant le nombre de neurones dans chaque couche
    Retourne une liste de matrices de poids pour chaque couche.
    """
    liste_W = []
    for i in range(len(taille_couches) - 1):
        W = np.random.randn(taille_couches[i], taille_couches[i + 1]) * np.sqrt(2.0 / taille_couches[i])  # Initialisation de Xavier
        liste_W.append(W)
    return liste_W

def initialiser_biais(taille_couches):
    """
    Initialise les biais du réseau de neurones.
    taille_couches : liste contenant le nombre de neurones dans chaque couche
    Retourne une liste de vecteurs de biais pour chaque couche.
    """
    liste_B = []
    for i in range(1, len(taille_couches)):
        B = np.zeros((1, taille_couches[i]))  # Initialisation des biais à zéro
        liste_B.append(B)
    return liste_B


######################################################
### Fonctions d'entrainement du réseau de neurones ###
######################################################
def entrainer_reseau_neurone(X_data, Y_data, liste_W, liste_B, alpha, taille_couches, nb_iterations):
    """
    Fonction principale du réseau de neurones.
    X_data : matrice d'entrée (taille : nombre d'exemples x input_size)
    Y_data : vecteur des étiquettes (taille : nombre d'exemples)
    liste_W : liste des matrices des poids pour chaque couche
    liste_B : liste des vecteurs des biais pour chaque couche
    alpha : taux d'apprentissage
    """
    nb_couches = len(taille_couches)
    nb_images = X_data.shape[0]  # Nombre d'images dans les données d'entraînement
    
    for iteration in range(nb_iterations):
        index = iteration % nb_images  # On s'assure que l'index reste dans les limites de la banque d'images

        X_sample = X_data[index:index+1] # Valeur de chaque pixels de l'image (première couche)
        etiquette = Y_data[index]  # Entier du chiffre associé à l'image


        liste_Z = [None]  # Liste pour stocker les sommes pondérées de chaque couche

        couche_1 = X_sample  # Couche d'entrée
        couches = [couche_1]  # Liste pour stocker les activations de chaque couche

        for i in range(1, nb_couches):
            Z_i = somme_ponderee(couches[i-1], liste_W[i-1], liste_B[i-1])  # Somme pondérée pour la couche cachée
            liste_Z.append(Z_i)  # Stocke la somme pondérée (indice 1 = couche 1, ...)
            couche_i = fonction_activation(Z_i)  # Application de la fonction d'activation pour calculer la couche suivante
            couches.append(couche_i)

        delta = calculer_gradiant(liste_W, couches, liste_Z, one_hot(etiquette))
        liste_W, liste_B = mise_a_jour_parametres(liste_W, liste_B, couches, delta, alpha)

    return liste_W, liste_B  # Retourne les poids et biais mis à jour

def calculer_gradiant(liste_poids, liste_couches, liste_Z, etiquette_vecteur):
    """
    Calcule le gradient pour chaque couche du réseau de neurones.
    liste_poids : liste des matrices des poids pour chaque couche
    liste_couches : liste des activations de chaque couche
    liste_Z : liste des sommes pondérées de chaque couche
    etiquette_vecteur : vecteur one-hot représentant l'étiquette réelle
    """

    nb_couches = len(liste_couches)
    delta = [None] * nb_couches  # Liste pour stocker les deltas pour chaque couche

    # Calcul du delta pour la couche de sortie : 
    delta[-1] = cout_mse_derivative(liste_couches[-1], etiquette_vecteur) * sigmoid_derivative(liste_Z[-1])  # Erreur en sortie

    for i in range(nb_couches - 2, 0, -1):  # Boucle pour les couches cachées
        delta[i] = np.dot(delta[i + 1], liste_poids[i].T) * sigmoid_derivative(liste_Z[i])  # Erreur pour la couche cachée

    return delta  # Retourne la liste des deltas pour chaque couche

def mise_a_jour_parametres(liste_poids, liste_biais, liste_couches, delta, alpha):
    """
    Met à jour les paramètres du réseau de neurones.
    liste_poids : liste des matrices des poids pour chaque couche
    liste_biais : liste des vecteurs des biais pour chaque couche
    liste_couches : liste des activations de chaque couche
    delta : liste des deltas pour chaque couche
    alpha : taux d'apprentissage
    Retourne les poids et biais mis à jour.
    """
    nb_couches = len(liste_couches)
    for i in range(1, nb_couches):
        dW = np.dot(liste_couches[i - 1].T, delta[i])  # Gradient pour les poids
        dB = np.sum(delta[i], axis=0, keepdims=True)  # Gradient pour les biais
        liste_poids[i - 1] -= alpha * dW  # Mise à jour des poids
        liste_biais[i - 1] -= alpha * dB  # Mise à jour des biais
    return liste_poids, liste_biais  # Retourne les poids et biais mis à jour


#####################################################
### Fonctions de validation du réseau de neurones ###
#####################################################

def verifier_coherence_gradients(X_sample, etiquette, liste_W, liste_B, epsilon=1e-5):
    """
    Vérifie la cohérence des gradients analytiques (rétropropagation)
    en les comparant aux gradients numériques (différences finies centrées).
    X_sample : une seule image de taille (1, 784)
    etiquette : entier du chiffre correspondant (0 à 9)
    """
    nb_couches = len(liste_W) + 1

    # 1. Passe avant et calcul du gradient analytique (ton code)
    liste_Z = [None]
    couches = [X_sample]
    for i in range(1, nb_couches):
        Z_i = somme_ponderee(couches[i - 1], liste_W[i - 1], liste_B[i - 1])
        liste_Z.append(Z_i)
        couches.append(fonction_activation(Z_i))

    delta = calculer_gradiant(liste_W, couches, liste_Z, one_hot(etiquette))

    print("=== VALIDATION DES GRADIENTS (DIFFÉRENCES FINIES) ===")
    for l in range(len(liste_W)):
        # Gradients analytiques de la couche l
        dW_analytique = np.dot(couches[l].T, delta[l + 1])
        dB_analytique = np.sum(delta[l + 1], axis=0, keepdims=True)

        # --- A. Vérification sur un échantillon de poids de la couche l ---
        erreurs_W = []
        # On teste 10 poids tirés au hasard dans la matrice W[l] pour aller vite
        for _ in range(10):
            r = np.random.randint(0, liste_W[l].shape[0])
            c = np.random.randint(0, liste_W[l].shape[1])

            valeur_initiale = liste_W[l][r, c]

            # Coût en w + epsilon
            liste_W[l][r, c] = valeur_initiale + epsilon
            _, cout_plus = test_reseau_neurone_unique(X_sample, etiquette, liste_W, liste_B)

            # Coût en w - epsilon
            liste_W[l][r, c] = valeur_initiale - epsilon
            _, cout_moins = test_reseau_neurone_unique(X_sample, etiquette, liste_W, liste_B)

            # On remet le poids à sa valeur exacte d'origine
            liste_W[l][r, c] = valeur_initiale

            # Gradient numérique et erreur relative
            grad_num = (cout_plus - cout_moins) / (2 * epsilon)
            grad_ana = dW_analytique[r, c]

            denom = abs(grad_ana) + abs(grad_num)
            if denom > 0:
                erreurs_W.append(abs(grad_ana - grad_num) / denom)
            else:
                erreurs_W.append(0.0)  # Si les deux gradients sont à 0, l'erreur est nulle

        # --- B. Vérification sur tous les biais de la couche l ---
        erreurs_B = []
        for c in range(liste_B[l].shape[1]):
            valeur_initiale = liste_B[l][0, c]

            liste_B[l][0, c] = valeur_initiale + epsilon
            _, cout_plus = test_reseau_neurone_unique(X_sample, etiquette, liste_W, liste_B)

            liste_B[l][0, c] = valeur_initiale - epsilon
            _, cout_moins = test_reseau_neurone_unique(X_sample, etiquette, liste_W, liste_B)

            liste_B[l][0, c] = valeur_initiale

            grad_num = (cout_plus - cout_moins) / (2 * epsilon)
            grad_ana = dB_analytique[0, c]

            denom = abs(grad_ana) + abs(grad_num)
            if denom > 0:
                erreurs_B.append(abs(grad_ana - grad_num) / denom)
            else:
                erreurs_B.append(0.0)

        print(f"Couche {l + 1} | Erreur relative max sur W : {max(erreurs_W):.2e} | sur B : {max(erreurs_B):.2e}")

###############################################
### Fonctions de test du réseau de neurones ###
###############################################
def test_reseau_neurone_unique(image, etiquette, liste_W, liste_B):
    """
    Teste le réseau de neurones sur un exemple donné.
    X_data : matrice d'entrée (taille : nombre d'exemples x input_size)
    Y_data : vecteur des étiquettes (taille : nombre d'exemples)
    liste_W : liste des matrices des poids pour chaque couche
    liste_B : liste des vecteurs des biais pour chaque couche
    Retourne la sortie du réseau de neurones pour l'exemple donné.
    """

    nb_couches = len(liste_W) + 1  # Nombre total de couches (entrée + cachées + sortie)
    couche = image  # Couche d'entrée
    for i in range(nb_couches - 1):
        Z = somme_ponderee(couche, liste_W[i], liste_B[i])  # Somme pondérée pour la couche actuelle
        couche = fonction_activation(Z)  # Application de la fonction d'activation sur la somme pondérée

    erreur = cout_mse(couche, one_hot(etiquette))  # Calcul de l'erreur entre la sortie du réseau et le vecteur d'étiquette
    return couche, erreur  # Retourne la sortie du réseau de neurones

def test_global_reseau_neurone(X_data, Y_data, liste_W, liste_B):
    """
    Teste le réseau de neurones sur l'ensemble des données de test.
    X_data : matrice d'entrée (taille : nombre d'exemples x input_size)
    Y_data : vecteur des étiquettes (taille : nombre d'exemples)
    liste_W : liste des matrices des poids pour chaque couche
    liste_B : liste des vecteurs des biais pour chaque couche
    Retourne le taux de réussite du réseau de neurones sur l'ensemble des données de test.
    """
    nb_couches = len(liste_W) + 1  # Nombre total de couches (entrée + cachées + sortie)
    nb_images_test = X_data.shape[0]  # Nombre d'images dans les données de test
    nb_reussites = 0  # Compteur pour le nombre de réussites
    erreur_moyenne = 0  # Compteur pour la moyenne des erreurs

    for index_image in range(nb_images_test):
        prediction, erreur = test_reseau_neurone_unique(X_data[index_image:index_image+1], Y_data[index_image:index_image+1], liste_W, liste_B)  # Test du réseau de neurones sur l'image d'index index_image
        if prediction_values(prediction) == Y_data[index_image]:
            nb_reussites += 1
        erreur_moyenne += erreur

    taux_reussite = nb_reussites / nb_images_test * 100  # Calcul du taux de réussite en pourcentage
    erreur_moyenne /= nb_images_test  # Calcul de l'erreur moyenne
    return taux_reussite, erreur_moyenne  # Retourne le taux de réussite et l'erreur moyenne du réseau de neurones sur l'ensemble des données de test

def prediction_values(prediction_vector):
    """
    Transforme la sortie du réseau de neurones en prédiction de chiffre.
    prediction_vector : vecteur de sortie du réseau de neurones (taille : 1 x 10)
    Retourne l'indice du maximum, qui correspond au chiffre prédit.
    """
    return int(np.argmax(prediction_vector))


######################
### Fonctions main ###
######################
def main_reseau(taille_couches, alpha, nb_image_train, test_gradients=False):
    X_data, Y_data = charger_donnees()

    X_train = X_data[:len(Y_data)*0.8]  # 80% des données pour l'entraînement
    Y_train = Y_data[:len(Y_data)*0.8]
    X_test = X_data[len(Y_data)*0.8:]
    Y_test = Y_data[len(Y_data)*0.8:]

    W = initialiser_poids(taille_couches)  # Initialisation de Xavier des poids
    B = initialiser_biais(taille_couches)  # Initialisation des biais à zéro
    W, B = entrainer_reseau_neurone(X_train, Y_train, W, B, alpha, taille_couches, nb_image_train)

    # Test global sur l'ensemble des données de test après l'entraînement
    taux_reussite, erreur_moyenne = test_global_reseau_neurone(X_test, Y_test, W, B)
    print(f"Taux de réussite : {taux_reussite} %")
    print(f"Erreur moyenne : {erreur_moyenne:.4f}")
    print("--------------------------------------------------\n")

    if test_gradients:
        print("Vérification de la cohérence des gradients...")
        verifier_coherence_gradients(X_train[0:1], Y_train[0], W, B)  # Vérification sur le premier exemple d'entraînement

    