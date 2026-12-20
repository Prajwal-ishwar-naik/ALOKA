CREATE TABLE IF NOT EXISTS Cyber_Evidence (
    EvidenceID INT AUTO_INCREMENT PRIMARY KEY,
    FIRNumber VARCHAR(50),
    IPAddress VARCHAR(50),
    CrimeType VARCHAR(100)
);

INSERT INTO Cyber_Evidence (FIRNumber, IPAddress, CrimeType) VALUES
('FIR-2026-001', '<SAMPLE_IP_1>', 'DDoS Attack'),
('FIR-2026-002', '<SAMPLE_IP_2>', 'Phishing Campaign'),
('FIR-2026-003', '<SAMPLE_IP_3>', 'Data Exfiltration');
