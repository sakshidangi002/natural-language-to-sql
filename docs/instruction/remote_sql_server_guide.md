# Remote SQL Server Connection Guide

## Prerequisites on Remote Server

### 1. SQL Server Configuration
- SQL Server must be running on the remote computer
- SQL Server Browser service should be running
- TCP/IP protocol must be enabled
- SQL Server must be configured to accept remote connections

### 2. Network Configuration
- Firewall must allow SQL Server port (default: 1433)
- Windows Firewall should allow SQL Server through
- Network connectivity between computers

### 3. Authentication Setup
- Create a SQL Server login with appropriate permissions
- Or configure Windows Authentication if on same domain

## Connection String Examples

### Username/Password Authentication
```
mssql+pyodbc://username:password@192.168.1.100:1433/YourDatabase?driver=ODBC+Driver+17+for+SQL+Server&TrustServerCertificate=yes
```

### Windows Authentication (if on same domain)
```
mssql+pyodbc://@192.168.1.100:1433/YourDatabase?driver=ODBC+Driver+17+for+SQL+Server&Trusted_Connection=yes&TrustServerCertificate=yes
```

## Troubleshooting Steps

### 1. Test Network Connectivity
```powershell
# Test if you can reach the server
ping 192.168.1.100

# Test if SQL Server port is open
telnet 192.168.1.100 1433
```

### 2. Check SQL Server Services on Remote Computer
```powershell
# Run on remote server
Get-Service -Name "*SQL*" | Where-Object {$_.Status -eq "Running"}
```

### 3. Verify SQL Server Configuration
- Open SQL Server Configuration Manager
- Enable TCP/IP protocol
- Set correct port number
- Restart SQL Server service

### 4. Firewall Configuration
- Allow SQL Server through Windows Firewall
- Add exception for port 1433
- Allow SQL Server Browser service

## Common Error Solutions

### "Target machine actively refused connection"
- SQL Server not running
- Wrong IP address or port
- Firewall blocking connection
- TCP/IP not enabled

### "Login timeout expired"
- Network connectivity issues
- SQL Server overloaded
- Wrong authentication credentials

### "Server not found or not accessible"
- Wrong server name/IP
- SQL Server Browser not running
- Network routing issues
